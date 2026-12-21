import torch
import math
from .difflogic import LogicLayer, GroupSum
import tempfile
import subprocess
import shutil
import ctypes
import numpy as np
import numpy.typing
import time
from typing import Union


ALL_OPERATIONS = [
    "zero",
    "and",
    "not_implies",
    "a",
    "not_implied_by",
    "b",
    "xor",
    "or",
    "not_or",
    "not_xor",
    "not_b",
    "implied_by",
    "not_a",
    "implies",
    "not_and",
    "one",
]

SCALAR_GATE_EXPRS = [
    "(uint8_t)0",          # 0: zero
    "({a} & {b})",         # 1: and
    "({a} & !({b}))",      # 2: not_implies  (A AND NOT B)
    "{a}",                 # 3: a
    "(!({a}) & {b})",      # 4: not_implied_by (NOT A AND B)
    "{b}",                 # 5: b
    "({a} ^ {b})",         # 6: xor
    "({a} | {b})",         # 7: or
    "!({a} | {b})",        # 8: not_or  (NOR)
    "!({a} ^ {b})",        # 9: not_xor (XNOR)
    "!({b})",              # 10: not_b
    "(!({b}) | {a})",      # 11: implied_by  (NOT B OR A)
    "!({a})",              # 12: not_a
    "(!({a}) | {b})",      # 13: implies     (NOT A OR B)
    "!({a} & {b})",        # 14: not_and (NAND)
    "(uint8_t)1",          # 15: one
]

BITS_TO_DTYPE = {8: "char", 16: "short", 32: "int", 64: "long long"}
BITS_TO_ZERO_LITERAL = {8: "(char) 0",
                        16: "(short) 0", 32: "0", 64: "0LL"}
BITS_TO_ONE_LITERAL = {8: "(char) 1",
                        16: "(short) 1", 32: "1", 64: "1LL"}
BITS_TO_C_DTYPE = {8: ctypes.c_int8, 16: ctypes.c_int16,
                   32: ctypes.c_int32, 64: ctypes.c_int64}
BITS_TO_NP_DTYPE = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}


class CompiledLogicNet(torch.nn.Module):
    def __init__(
            self,
            model: torch.nn.Sequential,
            device='cpu',
            num_bits=64,
            cpu_compiler='gcc',
            verbose=False,
    ):
        super(CompiledLogicNet, self).__init__()
        self.model = model
        self.device = device
        self.num_bits = num_bits
        self.cpu_compiler = cpu_compiler

        assert cpu_compiler in ["clang", "gcc"], cpu_compiler
        assert num_bits in [8, 16, 32, 64]

        if self.model is not None:
            layers = []

            self.num_inputs = None

            assert isinstance(self.model[-1], GroupSum), 'The last layer of the model must be GroupSum, but it is {} / {}' \
                                                         ' instead.'.format(type(self.model[-1]), self.model[-1])
            self.num_classes = self.model[-1].k

            first = True
            for layer in self.model:
                if isinstance(layer, LogicLayer):
                    if first:
                        self.num_inputs = layer.in_dim
                        first = False
                    self.num_out_per_class = layer.out_dim // self.num_classes
                    layers.append((layer.indices[0], layer.indices[1], layer.weights.argmax(1)))
                elif isinstance(layer, torch.nn.Flatten):
                    if verbose:
                        print('Skipping torch.nn.Flatten layer ({}).'.format(type(layer)))
                elif isinstance(layer, GroupSum):
                    if verbose:
                        print('Skipping GroupSum layer ({}).'.format(type(layer)))
                else:
                    assert False, 'Error: layer {} / {} unknown.'.format(type(layer), layer)

            self.layers = layers

            if verbose:
                print('`layers` created and has {} layers.'.format(len(layers)))

        self.lib_fn = None

    def get_gate_code(self, var1, var2, gate_op):
        operation_name = ALL_OPERATIONS[gate_op]

        if operation_name == "zero":
            res = BITS_TO_ZERO_LITERAL[self.num_bits]
        elif operation_name == "and":
            res = f"{var1} & {var2}"
        elif operation_name == "not_implies":
            res = f"{var1} & ~{var2}"
        elif operation_name == "a":
            res = f"{var1}"
        elif operation_name == "not_implied_by":
            res = f"{var2} & ~{var1}"
        elif operation_name == "b":
            res = f"{var2}"
        elif operation_name == "xor":
            res = f"{var1} ^ {var2}"
        elif operation_name == "or":
            res = f"{var1} | {var2}"
        elif operation_name == "not_or":
            res = f"~({var1} | {var2})"
        elif operation_name == "not_xor":
            res = f"~({var1} ^ {var2})"
        elif operation_name == "not_b":
            res = f"~{var2}"
        elif operation_name == "implied_by":
            res = f"~{var2} | {var1}"
        elif operation_name == "not_a":
            res = f"~{var1}"
        elif operation_name == "implies":
            res = f"~{var1} | {var2}"
        elif operation_name == "not_and":
            res = f"~({var1} & {var2})"
        elif operation_name == "one":
            res = f"~{BITS_TO_ZERO_LITERAL[self.num_bits]}"
        else:
            assert False, 'Operator {} unknown.'.format(operation_name)

        if self.num_bits == 8:
            res = f"(char) ({res})"
        elif self.num_bits == 16:
            res = f"(short) ({res})"

        return res

    def get_gate_code_scalar(self, var1, var2, gate_op):
        return SCALAR_GATE_EXPRS[gate_op].format(a=var1, b=var2)

    def get_layer_code_scalar(self, layer_a, layer_b, layer_op, layer_id, prefix_sums):
        code = []
        is_last  = (layer_id == len(prefix_sums) - 1)
        is_first = (layer_id == 0)
        for var_id, (gate_a, gate_b, gate_op) in enumerate(zip(layer_a, layer_b, layer_op)):
            if is_first:
                a, b = f"inp[{gate_a}]", f"inp[{gate_b}]"
            else:
                a = f"v{prefix_sums[layer_id - 1] + gate_a}"
                b = f"v{prefix_sums[layer_id - 1] + gate_b}"
            expr = self.get_gate_code_scalar(a, b, gate_op)
            if is_last:
                code.append(f"\tout[{var_id}] = {expr};")
            else:
                code.append(f"\tconst uint8_t v{prefix_sums[layer_id] + var_id} = {expr};")
        return code

    def get_layer_code(self, layer_a, layer_b, layer_op, layer_id, prefix_sums):
        code = []
        for var_id, (gate_a, gate_b, gate_op) in enumerate(zip(layer_a, layer_b, layer_op)):
            if self.device == 'cpu' and layer_id == len(prefix_sums) - 1:
                a = f"v{prefix_sums[layer_id - 1] + gate_a}"
                b = f"v{prefix_sums[layer_id - 1] + gate_b}"
                code.append(f"\tout[{var_id}] = {self.get_gate_code(a, b, gate_op)};")
            else:
                assert not (self.device == 'cpu' and layer_id >= len(prefix_sums) - 1), (layer_id, len(prefix_sums))
                if layer_id == 0:
                    a = f"inp[{gate_a}]"
                    b = f"inp[{gate_b}]"
                else:
                    a = f"v{prefix_sums[layer_id - 1] + gate_a}"
                    b = f"v{prefix_sums[layer_id - 1] + gate_b}"
                code.append(
                    f"\tconst {BITS_TO_DTYPE[self.num_bits]} v{prefix_sums[layer_id] + var_id} = {self.get_gate_code(a, b, gate_op)};"
                )
        return code

    def get_c_code(self):
        prefix_sums = [0]
        cur_count = 0
        for layer_a, layer_b, layer_op in self.layers[:-1]:
            cur_count += len(layer_a)
            prefix_sums.append(cur_count)

        code = [
            "#include <stddef.h>",
            "#include <stdlib.h>",
            "#include <stdbool.h>",
            "",
            f"void logic_gate_net({BITS_TO_DTYPE[self.num_bits]} const *inp, {BITS_TO_DTYPE[self.num_bits]} *out) {{",
        ]

        for layer_id, (layer_a, layer_b, layer_op) in enumerate(self.layers):
            code.extend(self.get_layer_code(layer_a, layer_b, layer_op, layer_id, prefix_sums))

        code.append("}")

        num_neurons_ll = self.layers[-1][0].shape[0]
        log2_of_num_neurons_per_class_ll = math.ceil(math.log2(num_neurons_ll / self.num_classes + 1))

        code.append(fr"""
void apply_logic_gate_net (bool const *inp, {BITS_TO_DTYPE[32]} *out, size_t len) {{
    {BITS_TO_DTYPE[self.num_bits]} *inp_temp = malloc({self.num_inputs}*sizeof({BITS_TO_DTYPE[self.num_bits]}));
    {BITS_TO_DTYPE[self.num_bits]} *out_temp = malloc({num_neurons_ll}*sizeof({BITS_TO_DTYPE[self.num_bits]}));
    {BITS_TO_DTYPE[self.num_bits]} *out_temp_o = malloc({log2_of_num_neurons_per_class_ll}*sizeof({BITS_TO_DTYPE[self.num_bits]}));
    
    for(size_t i = 0; i < len; ++i) {{
    
        // Converting the bool array into a bitpacked array
        for(size_t d = 0; d < {self.num_inputs}; ++d) {{
            {BITS_TO_DTYPE[self.num_bits]} res = {BITS_TO_ZERO_LITERAL[self.num_bits]};
            for(size_t b = 0; b < {self.num_bits}; ++b) {{
                res <<= 1;
                res += !!(inp[i * {self.num_inputs} * {self.num_bits} + ({self.num_bits} - b - 1) * {self.num_inputs} + d]);
            }}
            inp_temp[d] = res;
        }}
    
        // Applying the logic gate net
        logic_gate_net(inp_temp, out_temp);
        
        // GroupSum of the results via logic gate networks
        for(size_t c = 0; c < {self.num_classes}; ++c) {{  // for each class
            // Initialize the output bits
            for(size_t d = 0; d < {log2_of_num_neurons_per_class_ll}; ++d) {{
                out_temp_o[d] = {BITS_TO_ZERO_LITERAL[self.num_bits]};
            }}
            
            // Apply the adder logic gate network
            for(size_t a = 0; a < {self.layers[-1][0].shape[0] // self.num_classes}; ++a) {{
                {BITS_TO_DTYPE[self.num_bits]} carry = out_temp[c * {self.layers[-1][0].shape[0] // self.num_classes} + a];
                {BITS_TO_DTYPE[self.num_bits]} out_temp_o_d;
                for(int d = {log2_of_num_neurons_per_class_ll} - 1; d >= 0; --d) {{
                    out_temp_o_d  = out_temp_o[d];
                    out_temp_o[d] = carry ^ out_temp_o_d;
                    carry         = carry & out_temp_o_d;
                }}
            }}
            
            // Unpack the result bits
            for(size_t b = 0; b < {self.num_bits}; ++b) {{
                const {BITS_TO_DTYPE[self.num_bits]} bit_mask = {BITS_TO_ONE_LITERAL[self.num_bits]} << b;
                {BITS_TO_DTYPE[32]} res = 0;
                for(size_t d = 0; d < {log2_of_num_neurons_per_class_ll}; ++d) {{
                    res <<= 1;
                    res += !!(out_temp_o[d] & bit_mask);
                }}
                out[(i * {self.num_bits} + b) * {self.num_classes} + c] = res;
            }}
        }}
    }}
    free(inp_temp);
    free(out_temp);
    free(out_temp_o);
}}
""")

        return "\n".join(code)

    def _bench_common_header(self, dtype, zero, one, log2_bits, neurons_per_class):
        """Shared C helpers: ripple-carry adder body and packed comparator body."""
        return (dtype, zero, one, log2_bits, neurons_per_class)

    def get_c_benchmark_code(self,
                              data_path: str,
                              num_warmup: int = 500,
                              num_repeats: int = 100_000,
                              variant: str = 'gates') -> str:
        """
        Generate a minimal self-contained C benchmark for one variant.

        variant:
          'gates'      – packed int64 gate pass only (no groupsum)
          'full_gs'    – packed gate pass + ripple-carry adder + full unpack
          'packed_cmp' – packed gate pass + ripple-carry adder + packed compare
                         (2-class only, no per-sample unpack)
          'scalar'     – scalar uint8_t per-sample evaluation (no int64 packing)

        Each binary contains only the code for its variant: distinct warmup,
        distinct timed loop, and no shared data structures with other variants.
        """
        _VARIANTS = ('gates', 'full_gs', 'packed_cmp', 'scalar')
        assert variant in _VARIANTS, f"variant must be one of {_VARIANTS}, got {variant!r}"
        if variant == 'packed_cmp':
            assert self.num_classes == 2, "packed_cmp requires num_classes == 2"

        num_neurons_ll  = self.layers[-1][0].shape[0]
        log2_bits       = math.ceil(math.log2(num_neurons_ll / self.num_classes + 1))
        neurons_per_class = num_neurons_ll // self.num_classes

        dtype = BITS_TO_DTYPE[self.num_bits]
        zero  = BITS_TO_ZERO_LITERAL[self.num_bits]
        one   = BITS_TO_ONE_LITERAL[self.num_bits]

        prefix_sums = [0]
        cur_count = 0
        for layer_a, layer_b, layer_op in self.layers[:-1]:
            cur_count += len(layer_a)
            prefix_sums.append(cur_count)

        c = []   # generated lines

        # ── includes ──────────────────────────────────────────────────────────
        c += ['#include <stddef.h>', '#include <stdint.h>',
              '#include <stdbool.h>', '#include <stdio.h>', '#include <stdlib.h>',
              '#include <time.h>', '']

        # ── global sinks (declared first so all functions can reference them) ─
        c += [f'static volatile {dtype} _sink = 0;',
              f'static volatile int _sink_i = 0;', '']

        # ── packed gate network (used by gates / full_gs / packed_cmp) ────────
        if variant in ('gates', 'full_gs', 'packed_cmp'):
            c.append(f'static __attribute__((noinline)) void logic_gate_net({dtype} const *inp, {dtype} *out) {{')
            for lid, (la, lb, lo) in enumerate(self.layers):
                c.extend(self.get_layer_code(la, lb, lo, lid, prefix_sums))
            c += ['}', '']

        # ── groupsum: ripple-carry adder + full unpack ─────────────────────────
        if variant == 'full_gs':
            c.append(f'static __attribute__((noinline)) void groupsum({dtype} const *out_temp, int *result) {{')
            c.append(f'    {dtype} acc[{log2_bits}], carry, t;')
            c.append(f'    for (size_t cl = 0; cl < {self.num_classes}; ++cl) {{')
            c.append(f'        for (size_t d = 0; d < {log2_bits}; ++d) acc[d] = {zero};')
            c.append(f'        for (size_t a = 0; a < {neurons_per_class}; ++a) {{')
            c.append(f'            carry = out_temp[cl * {neurons_per_class} + a];')
            c.append(f'            for (int d = {log2_bits}-1; d >= 0; --d) {{')
            c.append(f'                t = acc[d]; acc[d] = carry ^ t; carry = carry & t;')
            c.append(f'            }}')
            c.append(f'        }}')
            c.append(f'        for (size_t b = 0; b < {self.num_bits}; ++b) {{')
            c.append(f'            const {dtype} mask = {one} << b;')
            c.append(f'            int res = 0;')
            c.append(f'            for (size_t d = 0; d < {log2_bits}; ++d) {{')
            c.append(f'                res <<= 1; res += !!(acc[d] & mask);')
            c.append(f'            }}')
            c.append(f'            result[b * {self.num_classes} + cl] = res;')
            c.append(f'        }}')
            c.append(f'    }}')
            c += ['}', '']

        # ── packed magnitude comparator (2-class, no unpack) ─────────────────
        if variant == 'packed_cmp':
            c.append(f'static __attribute__((noinline)) {dtype} groupsum_packed_cmp({dtype} const *out_temp) {{')
            c.append(f'    {dtype} acc0[{log2_bits}], acc1[{log2_bits}], carry, t;')
            c.append(f'    int d, a;')
            c.append(f'    for (d = 0; d < {log2_bits}; d++) acc0[d] = acc1[d] = {zero};')
            c.append(f'    for (a = 0; a < {neurons_per_class}; a++) {{')
            c.append(f'        carry = out_temp[a];')
            c.append(f'        for (d = {log2_bits}-1; d >= 0; d--) {{ t = acc0[d]; acc0[d] = carry ^ t; carry = carry & t; }}')
            c.append(f'    }}')
            c.append(f'    for (a = 0; a < {neurons_per_class}; a++) {{')
            c.append(f'        carry = out_temp[{neurons_per_class} + a];')
            c.append(f'        for (d = {log2_bits}-1; d >= 0; d--) {{ t = acc1[d]; acc1[d] = carry ^ t; carry = carry & t; }}')
            c.append(f'    }}')
            c.append(f'    {dtype} gt = {zero};')
            c.append(f'    for (int j = {log2_bits}-1; j >= 0; j--) {{')
            c.append(f'        {dtype} av = acc0[j], bv = acc1[j];')
            c.append(f'        gt = (av & ~bv) | (gt & ~(av ^ bv));')
            c.append(f'    }}')
            c.append(f'    __asm__ volatile("" : "+m"(gt) : : );')
            c += ['    return gt;', '}', '']

        # ── scalar per-sample network ──────────────────────────────────────────
        if variant == 'scalar':
            c.append(f'static __attribute__((noinline)) int logic_gate_net_scalar(uint8_t const *inp) {{')
            c.append(f'    uint8_t out[{num_neurons_ll}];')
            for lid, (la, lb, lo) in enumerate(self.layers):
                c.extend(self.get_layer_code_scalar(la, lb, lo, lid, prefix_sums))
            c.append(f'    __asm__ volatile("" : "+m"(out[0]) : : );')
            c.append(f'    int counts[{self.num_classes}];')
            c.append(f'    for (int cl = 0; cl < {self.num_classes}; cl++) counts[cl] = 0;')
            c.append(f'    for (int i = 0; i < {num_neurons_ll}; i++) counts[i / {neurons_per_class}] += out[i];')
            c.append(f'    int best = 0;')
            c.append(f'    for (int cl = 1; cl < {self.num_classes}; cl++) if (counts[cl] > counts[best]) best = cl;')
            c += ['    return best;', '}', '']

        # ── main ──────────────────────────────────────────────────────────────
        # The timed batch count can be given as argument; num_repeats is the default.
        c.append('int main(int argc, char **argv) {')
        c.append(f'    const long repeats = argc > 1 ? atol(argv[1]) : {num_repeats};')

        # declarations
        if variant in ('gates', 'full_gs', 'packed_cmp'):
            c.append(f'    {dtype} inp_packed[{self.num_inputs}], out_packed[{num_neurons_ll}];')
        if variant == 'full_gs':
            c.append(f'    int result[{self.num_bits} * {self.num_classes}];')
        if variant == 'packed_cmp':
            c.append(f'    {dtype} cmp_result = {zero};')
        if variant == 'scalar':
            c.append(f'    {dtype} inp_packed[{self.num_inputs}];')
            c.append(f'    uint8_t inp_scalar[{self.num_inputs}];')
            c.append(f'    int scalar_result = 0;')
        c.append('')

        # read input
        c.append(f'    FILE *f = fopen("{data_path}", "rb");')
        c.append(f'    if (!f) {{ fprintf(stderr, "Cannot open {data_path}\\n"); return 1; }}')
        c.append(f'    if (fread(inp_packed, sizeof({dtype}), {self.num_inputs}, f) != (size_t){self.num_inputs}) {{')
        c.append(f'        fprintf(stderr, "Short read\\n"); return 1; }}')
        c.append(f'    fclose(f);')
        if variant == 'scalar':
            c.append(f'    for (int d = 0; d < {self.num_inputs}; d++)')
            c.append(f'        inp_scalar[d] = (uint8_t)((inp_packed[d] >> 0) & 1LL);')
        c.append('')

        # warmup (only this variant's code)
        c.append(f'    for (int i = 0; i < {num_warmup}; i++) {{')
        if variant in ('gates', 'full_gs', 'packed_cmp'):
            c.append(f'        logic_gate_net(inp_packed, out_packed);')
        if variant == 'full_gs':
            c.append(f'        groupsum(out_packed, result);')
        if variant == 'packed_cmp':
            c.append(f'        cmp_result = groupsum_packed_cmp(out_packed);')
        if variant == 'scalar':
            c.append(f'        scalar_result = logic_gate_net_scalar(inp_scalar);')
        c.append(f'    }}')
        # sink warmup outputs so they're not DCE'd
        if variant in ('gates', 'full_gs', 'packed_cmp'):
            c.append(f'    _sink = out_packed[0];')
        if variant == 'full_gs':
            c.append(f'    _sink_i = result[0];')
        if variant == 'packed_cmp':
            c.append(f'    _sink = cmp_result;')
        if variant == 'scalar':
            c.append(f'    _sink_i = scalar_result;')
        c.append('')

        # timed loop
        c += ['    struct timespec t0, t1;',
              '    clock_gettime(CLOCK_MONOTONIC, &t0);',
              f'    for (long i = 0; i < repeats; i++) {{',
              '        __asm__ volatile("" ::: "memory");']
        if variant in ('gates', 'full_gs', 'packed_cmp'):
            c.append(f'        logic_gate_net(inp_packed, out_packed);')
        if variant == 'full_gs':
            c.append(f'        groupsum(out_packed, result);')
        if variant == 'packed_cmp':
            c.append(f'        __asm__ volatile("" ::: "memory");')
            c.append(f'        cmp_result = groupsum_packed_cmp(out_packed);')
        if variant == 'scalar':
            c.append(f'        scalar_result = logic_gate_net_scalar(inp_scalar);')
        c += ['    }', '    clock_gettime(CLOCK_MONOTONIC, &t1);']

        # sink timed outputs
        if variant in ('gates',):
            c.append(f'    _sink = out_packed[0];')
        if variant == 'full_gs':
            c.append(f'    _sink_i = result[0];')
        if variant == 'packed_cmp':
            c.append(f'    _sink = cmp_result;')
        if variant == 'scalar':
            c.append(f'    _sink_i = scalar_result;')
        c.append('')

        # timing calculation — scalar divides by num_repeats only (1 sample/call)
        # packed divides by num_repeats * num_bits (64 samples/call)
        divisor = '(double)repeats' if variant == 'scalar' else f'(double)repeats * {self.num_bits}'
        c.append(f'    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / ({divisor});')
        c.append(f'    printf("Per sample: %.4f ns\\n", ns);')
        # What the batch was predicted as, for the caller to check.
        if variant == 'packed_cmp':
            c.append('    printf("Class 0 ahead: %llx\\n", (unsigned long long)cmp_result);')
        if variant == 'full_gs':
            c.append(f'    printf("Counts:");')
            c.append(f'    for (int i = 0; i < {self.num_bits} * {self.num_classes}; i++) printf(" %d", result[i]);')
            c.append(f'    printf("\\n");')
        c.append(f'    return 0;')
        c.append('}')

        return '\n'.join(c)

    def compile_benchmark(
            self,
            data_path: str,
            num_warmup: int = 500,
            num_repeats: int = 100_000,
            save_exe_path: str = None,
            opt_level: int = 1,
            verbose: bool = False,
            variant: str = 'gates',
    ) -> str:
        import os as _os
        code = self.get_c_benchmark_code(data_path, num_warmup, num_repeats, variant)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.c', delete=False) as c_file:
            c_file.write(code)
            c_path = c_file.name

        exe_path = save_exe_path if save_exe_path else _os.path.join(
            tempfile.gettempdir(), f'lgn_bench_{variant}')

        t_s = time.time()
        result = subprocess.run(
            [self.cpu_compiler, f'-O{opt_level}', '-o', exe_path, c_path],
            capture_output=not verbose,
        )
        _os.unlink(c_path)

        if result.returncode != 0:
            print(result.stderr.decode())
            raise RuntimeError(f'Benchmark ({variant}) compilation failed with code {result.returncode}')

        if verbose:
            print(f'[{variant}] compiled in {time.time() - t_s:.1f}s  ->  {exe_path}')
        return exe_path

    def compile(self, opt_level=1, save_lib_path=None, verbose=False):
        """
        Regarding the optimization level for C compiler:

        compilation time vs. call time for 48k lines of code
        -O0 -> 5.5s compiling -> 269ms call
        -O1 -> 190s compiling -> 125ms call
        -O2 -> 256s compiling -> 130ms call
        -O3 -> 346s compiling -> 124ms call

        :param opt_level: optimization level for C compiler
        :param save_lib_path: (optional) where to save the .so shared object library
        :param verbose:
        :return:
        """

        with tempfile.NamedTemporaryFile(suffix=".so") as lib_file:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".c" if self.device != "cuda" else ".cu"
            ) as c_file:
                if self.device == 'cpu':
                    code = self.get_c_code()
                else:
                    assert False, 'Device {} not supported.'.format(self.device)

                if verbose and len(code.split('\n')) <= 200:
                    print()
                    print()
                    print(code)
                    print()
                    print()

                c_file.write(code)
                c_file.flush()

                if verbose:
                    print('C code created and has {} lines. (temp location {})'.format(len(code.split('\n')), c_file.name))

                t_s = time.time()
                if self.device == 'cpu':
                    compiler_out = subprocess.run(
                        [
                            self.cpu_compiler,
                            "-shared",
                            "-fPIC",
                            "-O{}".format(opt_level),
                            # "-march=native",  # removed for compatibility with Apple Silicon: https://stackoverflow.com/questions/65966969/why-does-march-native-not-work-on-apple-m1
                            "-o",
                            lib_file.name,
                            c_file.name,
                        ]
                    )
                else:
                    assert False, 'Device {} not supported.'.format(self.device)

                if compiler_out.returncode != 0:
                    raise RuntimeError(
                        f'compilation exited with error code {compiler_out.returncode}')

                print('Compiling finished in {:.3f} seconds.'.format(time.time() - t_s))

            if save_lib_path is not None:
                shutil.copy(lib_file.name, save_lib_path)
                if verbose:
                    print('lib_file copied from {} to {} .'.format(lib_file.name, save_lib_path))

            lib = ctypes.cdll.LoadLibrary(lib_file.name)

            lib_fn = lib.apply_logic_gate_net
            lib_fn.restype = None
            lib_fn.argtypes = [
                np.ctypeslib.ndpointer(
                    ctypes.c_bool, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(
                    BITS_TO_C_DTYPE[32], flags="C_CONTIGUOUS"),
                ctypes.c_size_t,
            ]

        self.lib_fn = lib_fn

    @staticmethod
    def load(save_lib_path, num_classes, num_bits):

        self = CompiledLogicNet(None, num_bits=num_bits)
        self.num_classes = num_classes

        lib = ctypes.cdll.LoadLibrary(save_lib_path)

        lib_fn = lib.apply_logic_gate_net
        lib_fn.restype = None
        lib_fn.argtypes = [
            np.ctypeslib.ndpointer(
                ctypes.c_bool, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(
                BITS_TO_C_DTYPE[32], flags="C_CONTIGUOUS"),
            ctypes.c_size_t,
        ]

        self.lib_fn = lib_fn
        return self

    def forward(
            self,
            x: Union[torch.BoolTensor, numpy.typing.NDArray[np.bool_]],
            verbose: bool = False
    ) -> torch.IntTensor:
        if isinstance(x, torch.Tensor):
            x = x.numpy()

        batch_size_div_bits = math.ceil(x.shape[0] / self.num_bits)
        pad_len = batch_size_div_bits * self.num_bits - x.shape[0]
        x = np.concatenate([x, np.zeros_like(x[:pad_len])])

        if verbose:
            print('x.shape', x.shape)

        out = np.zeros(
            x.shape[0] * self.num_classes, dtype=BITS_TO_NP_DTYPE[32]
        )
        x = x.reshape(-1)

        self.lib_fn(x, out, batch_size_div_bits)

        out = torch.tensor(out).view(batch_size_div_bits * self.num_bits, self.num_classes)
        if pad_len > 0:
            out = out[:-pad_len]
        if verbose:
            print('out.shape', out.shape)

        return out

