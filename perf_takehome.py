"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import itertools
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.vconst_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # instrs = []
        # for x in slots:
        #     if len(x) > 2:
        #         engine = x[0]
        #         instrs__ = x[1:]
        #         instrs.append({engine: instrs__})
        #     else:
        #         engine, slot = x
        #         instrs.append({engine: [slot]})
        # return instrs

        # Greedy instruction scheduler: maximize parallelism, respect dependencies and slot limits
        from collections import defaultdict, deque

        # 1. Build dependency graph: each slot depends on its input scratch addresses
        # 2. Schedule slots into instructions, maximizing parallelism

        SLOT_LIMITS_LOCAL = dict(SLOT_LIMITS)
        # Track when each scratch address is last written (for dependency)
        last_write = defaultdict(lambda: -1)
        # Track when each scratch address is last read (for dependency)
        last_read = defaultdict(lambda: -1)
        # For each slot, record dependencies (indices of slots it depends on)
        slot_deps = []
        # For each slot, record which scratch addresses it writes
        slot_writes = []
        # For each slot, record which scratch addresses it reads
        slot_reads = []

        def get_writes(engine, args):
            # Returns set of scratch addresses written by this slot
            if engine in ("alu", "valu", "load", "store", "flow"):
                op = args[0]
                if engine == "alu":
                    if op in {"+", "-", "*", "//", "cdiv", "^", "&", "|", "<<", ">>", "%", "<", "=="}:
                        return {args[1]}
                elif engine == "valu":
                    # treat all valu as atomic vector op
                    return set(args[1] + vi for vi in range(VLEN))
                elif engine == "load":
                    if op == "load":
                        return {args[1]}
                    elif op == "load_offset":
                        # load_offset writes a single lane at dest+offset
                        return {args[1] + args[3]}
                    elif op == "vload":
                        return set(args[1] + vi for vi in range(VLEN))
                    elif op == "const":
                        return {args[1]}
                elif engine == "store":
                    return set()
                elif engine == "flow":
                    if op in {"select", "add_imm"}:
                        return {args[1]}
                    elif op == "vselect":
                        return set(args[1] + vi for vi in range(VLEN))
                    elif op == "coreid":
                        return {args[1]}
                    else:
                        return set()
            return set()

        def get_reads(engine, args):
            # Returns set of scratch addresses read by this slot
            if engine in ("alu", "valu", "load", "store", "flow"):
                op = args[0]
                if engine == "alu":
                    if op in {"+", "-", "*", "//", "cdiv", "^", "&", "|", "<<", ">>", "%", "<", "=="}:
                        return {args[2], args[3]}
                elif engine == "valu":
                    if op in {"+", "-", "*", "//", "cdiv", "^", "&", "|", "<<", ">>", "%", "<", "=="}:
                        return set(args[2] + vi for vi in range(VLEN)) | set(args[3] + vi for vi in range(VLEN))
                elif engine == "load":
                    if op == "load":
                        return {args[2]}
                    elif op == "load_offset":
                        # load_offset reads the lane at addr+offset
                        return {args[2] + args[3]}
                    elif op == "vload":
                        # vload reads a scalar address (addr), not per-lane scratch
                        return {args[2]}
                    elif op == "const":
                        return set()
                elif engine == "store":
                    op = args[0]
                    if op == "store":
                        return {args[1], args[2]}
                    elif op == "vstore":
                        # vstore reads a scalar address and a vector src
                        return {args[1]} | set(args[2] + vi for vi in range(VLEN))
                elif engine == "flow":
                    if op == "select":
                        return {args[2], args[3], args[4]}
                    elif op == "add_imm":
                        return {args[2]}
                    elif op == "vselect":
                        return set(args[2] + vi for vi in range(VLEN)) | set(args[3] + vi for vi in range(VLEN)) | set(args[4] + vi for vi in range(VLEN))
                    elif op == "coreid":
                        return set()
                    elif op in {"halt", "pause", "trace_write"}:
                        return set()
                    elif op == "cond_jump":
                        return {args[1], args[2]}
                    elif op == "cond_jump_rel":
                        return {args[1]}
                    elif op == "jump":
                        return {args[1]}
                    elif op == "jump_indirect":
                        return {args[1]}
            return set()
        # For debug slots, ignore dependencies

        for idx, slot in enumerate(slots):
            engine, args = slot[0], slot[1]
            writes = get_writes(engine, args)
            reads = get_reads(engine, args)
            slot_writes.append(writes)
            slot_reads.append(reads)
            # Find dependencies: any slot that writes to a scratch address we read
            deps = set()
            for r in reads:
                if last_write[r] != -1:
                    deps.add(last_write[r])
            for w in writes:
                if last_read[w] != -1:
                    deps.add(last_read[w])

            for r in reads:
                last_read[r] = idx
            for w in writes:
                last_write[w] = idx
            
            slot_deps.append(deps)

        # Output dependencies in Graphviz format for debugging
        # Attach slot index and engine to each node for easier debugging
        with open("dependency_graph.dot", "w") as f:
            f.write("digraph G {\n")
            for i, deps in enumerate(slot_deps):
                engine = slots[i][0]
                f.write(f'  {i} [label="{i}: {engine}"];\n')
                for d in deps:
                    f.write(f"  {d} -> {i};\n")
            f.write("}\n")

        # Track which slots are ready to schedule (dependencies satisfied)
        n = len(slots)
        unscheduled = set(range(n))
        ready = set(i for i in range(n) if not slot_deps[i])
        # For each slot, track how many dependencies remain
        dep_count = [len(slot_deps[i]) for i in range(n)]
        # For each slot, track which slots depend on it
        dependents = [[] for _ in range(n)]
        for i in range(n):
            for d in slot_deps[i]:
                dependents[d].append(i)

        instrs = []
        # For each engine, track how many slots are available this cycle
        while unscheduled:
            slots_this_instr = defaultdict(list)
            slots_used = defaultdict(int)
            scheduled_now = set()
            # Try to schedule as many ready slots as possible, up to slot limits
            for i in sorted(ready):
                engine, args = slots[i][0], slots[i][1]
                if slots_used[engine] < SLOT_LIMITS_LOCAL.get(engine, 1):
                    slots_this_instr[engine].append(args)
                    slots_used[engine] += 1
                    scheduled_now.add(i)
            if not scheduled_now:
                # Deadlock (should not happen if dependencies are correct)
                raise RuntimeError("No slots can be scheduled, possible dependency cycle or slot overuse")
            # Remove scheduled slots from unscheduled/ready, update dependents
            print(slots_this_instr)
            unscheduled -= scheduled_now
            ready -= scheduled_now
            for i in scheduled_now:
                for d in dependents[i]:
                    dep_count[d] -= 1
                    if dep_count[d] == 0:
                        ready.add(d)
            instrs.append(dict(slots_this_instr))
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def scratch_vconst(self, val, name=None):
        if val not in self.vconst_map:
            addr = self.alloc_scratch(name, VLEN)
            self.add("load", ("const", addr, val))
            self.add("valu", ("vbroadcast", addr, addr))
            self.vconst_map[val] = addr
        return self.vconst_map[val]

    def build_hash_original(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots


    def build_hash(self, vval_hash_addr, vtmp1, vtmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("valu", (op1, vtmp1, vval_hash_addr, self.scratch_vconst(val1))))
            slots.append(("valu", (op3, vtmp2, vval_hash_addr, self.scratch_vconst(val3))))
            slots.append(("valu", (op2, vval_hash_addr, vtmp1, vtmp2)))
            # slots.append(("debug", ("compare", vval_hash_addr, (round, i, "hash_stage", hi))))

        return slots



    def build_kernel_original(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Pause instructions are matched up with yield statements in the reference
        # kernel to let you debug at intermediate steps. The testing harness in this
        # file requires these match up to the reference kernel's yields, but the
        # submission harness ignores them.
        self.add("flow", ("pause",))
        # Any debug engine instruction is ignored by the submission simulator
        self.add("debug", ("comment", "Starting loop"))

        body = []  # array of slots

        # Scalar scratch registers
        tmp_idx = self.alloc_scratch("tmp_idx")
        tmp_val = self.alloc_scratch("tmp_val")
        tmp_node_val = self.alloc_scratch("tmp_node_val")
        tmp_addr = self.alloc_scratch("tmp_addr")

        for round in range(rounds):
            for i in range(batch_size):
                i_const = self.scratch_const(i)
                # idx = mem[inp_indices_p + i]
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("load", ("load", tmp_idx, tmp_addr)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "idx"))))
                # val = mem[inp_values_p + i]
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("load", ("load", tmp_val, tmp_addr)))
                body.append(("debug", ("compare", tmp_val, (round, i, "val"))))
                # node_val = mem[forest_values_p + idx]
                body.append(("alu", ("+", tmp_addr, self.scratch["forest_values_p"], tmp_idx)))
                body.append(("load", ("load", tmp_node_val, tmp_addr)))
                body.append(("debug", ("compare", tmp_node_val, (round, i, "node_val"))))
                # val = myhash(val ^ node_val)
                body.append(("alu", ("^", tmp_val, tmp_val, tmp_node_val)))
                body.extend(self.build_hash_original(tmp_val, tmp1, tmp2, round, i))
                body.append(("debug", ("compare", tmp_val, (round, i, "hashed_val"))))
                # idx = 2*idx + (1 if val % 2 == 0 else 2)
                body.append(("alu", ("%", tmp1, tmp_val, two_const)))
                body.append(("alu", ("==", tmp1, tmp1, zero_const)))
                body.append(("flow", ("select", tmp3, tmp1, one_const, two_const)))
                body.append(("alu", ("*", tmp_idx, tmp_idx, two_const)))
                body.append(("alu", ("+", tmp_idx, tmp_idx, tmp3)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "next_idx"))))
                # idx = 0 if idx >= n_nodes else idx
                body.append(("alu", ("<", tmp1, tmp_idx, self.scratch["n_nodes"])))
                body.append(("flow", ("select", tmp_idx, tmp1, tmp_idx, zero_const)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "wrapped_idx"))))
                # mem[inp_indices_p + i] = idx
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("store", ("store", tmp_addr, tmp_idx)))
                # mem[inp_values_p + i] = val
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("store", ("store", tmp_addr, tmp_val)))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
        self.instrs.append({"flow": [("pause",)]})



    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        UNROLL_FACTOR = 16

        print(f"Forest height: {forest_height}, n_nodes: {n_nodes}, batch_size: {batch_size}, rounds: {rounds}")
        print(f"VLEN: {VLEN}, UNROLL_FACTOR: {UNROLL_FACTOR}, N_CORES: {N_CORES}, Scratch size: {SCRATCH_SIZE}")
        
        tmp1 = self.alloc_scratch("tmp1")

        # Allocate per-unroll scratch registers as lists
        vtmp1 = [self.alloc_scratch(f"vtmp1_{k}", VLEN) for k in range(UNROLL_FACTOR)]
        vtmp2 = [self.alloc_scratch(f"vtmp2_{k}", VLEN) for k in range(UNROLL_FACTOR)]
        vtmp3 = [self.alloc_scratch(f"vtmp3_{k}", VLEN) for k in range(UNROLL_FACTOR)]
        vtmp4 = [self.alloc_scratch(f"vtmp4_{k}", VLEN) for k in range(UNROLL_FACTOR)]
        vtmp5 = [self.alloc_scratch(f"vtmp5_{k}", VLEN) for k in range(UNROLL_FACTOR)]

        tmp_vidx      = [self.alloc_scratch(f"tmp_vidx_{k}",      VLEN) for k in range(UNROLL_FACTOR)]
        tmp_vval      = [self.alloc_scratch(f"tmp_vval_{k}",      VLEN) for k in range(UNROLL_FACTOR)]
        tmp_vnode_val = [self.alloc_scratch(f"tmp_vnode_val_{k}", VLEN) for k in range(UNROLL_FACTOR)]
        tmp_vaddr     = [self.alloc_scratch(f"tmp_vaddr_{k}",     VLEN) for k in range(UNROLL_FACTOR)]

        indices_p = [self.alloc_scratch(f"indices_p_{k}") for k in range(UNROLL_FACTOR)]
        values_p  = [self.alloc_scratch(f"values_p_{k}")  for k in range(UNROLL_FACTOR)]

        vforest_p = self.alloc_scratch("vforest_p", VLEN)
        v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)

        init_vars = [
            "rounds", "n_nodes", "batch_size", "forest_height",
            "forest_values_p", "inp_indices_p", "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        self.add("valu", ("vbroadcast", vforest_p, self.scratch["forest_values_p"]))
        self.add("valu", ("vbroadcast", v_n_nodes, self.scratch["n_nodes"]))

        zero_const     = self.scratch_const(0)
        one_const      = self.scratch_const(1)
        two_const      = self.scratch_const(2)
        vl_stride_const = self.scratch_const(VLEN)

        vzero_const = self.scratch_vconst(0)
        vone_const  = self.scratch_vconst(1)
        vtwo_const  = self.scratch_vconst(2)

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting loop"))

        body = []

        print(f"VLEN = {VLEN}")
        print(f"batch_size = {batch_size}")
        print(f"iterations = {batch_size // VLEN}")

        assert batch_size % VLEN == 0, "Batch size must be a multiple of VLEN for vectorized kernel"


        for round in range(rounds):
            for loop_i in range(0, batch_size, VLEN * UNROLL_FACTOR):
                for k in range(UNROLL_FACTOR):
                    i = loop_i + k * VLEN
                    i_const = self.scratch_const(i)

                    body.append(("alu", ("+", indices_p[k], self.scratch["inp_indices_p"], i_const)))
                    body.append(("alu", ("+", values_p[k],  self.scratch["inp_values_p"],  i_const)))
                    body.append(("load", ("vload", tmp_vidx[k], indices_p[k])))
                    body.append(("load", ("vload", tmp_vval[k], values_p[k])))

                    body.append(("valu", ("+", tmp_vaddr[k], vforest_p, tmp_vidx[k])))

                    for j in range(VLEN):
                        body.append(("load", ("load_offset", tmp_vnode_val[k], tmp_vaddr[k], j)))


                    body.append(("valu", ("^", tmp_vval[k], tmp_vval[k], tmp_vnode_val[k])))
                    body.extend(self.build_hash(tmp_vval[k], vtmp4[k], vtmp5[k], round, i))

                    # idx = 2*idx + (1 if val % 2 == 0 else 2)
                    body.append(("valu", ("%",  vtmp1[k], tmp_vval[k], vtwo_const)))
                    body.append(("valu", ("==", vtmp1[k], vtmp1[k], vzero_const)))
                    body.append(("flow", ("vselect", vtmp3[k], vtmp1[k], vone_const, vtwo_const)))
                    body.append(("valu", ("*", tmp_vidx[k], tmp_vidx[k], vtwo_const)))
                    body.append(("valu", ("+", tmp_vidx[k], tmp_vidx[k], vtmp3[k])))

                    body.append(("valu", ("<", vtmp1[k], tmp_vidx[k], v_n_nodes)))
                    body.append(("flow", ("vselect", tmp_vidx[k], vtmp1[k], tmp_vidx[k], vzero_const)))

                    body.append(("store", ("vstore", indices_p[k], tmp_vidx[k])))
                    body.append(("store", ("vstore", values_p[k],  tmp_vval[k])))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
