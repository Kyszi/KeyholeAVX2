//! The card's matrix units (VK_KHR_cooperative_matrix) for a long piece's products.
//!
//! wgpu's shader language cannot express a cooperative matrix, and no shader compiler is part of
//! the engine, so the kernels here are written as SPIR-V words by the engine's own code (`Spv`,
//! a small emitter of the few instructions they use) and handed to the device as they are
//! (`Gpu::spirv_kernel`, wgpu's SPIR-V passthrough). The device enables the extension, its
//! feature and 16-bit floats in kernels where it offers them (`offered`) and KEYHOLE_MMA is not 0
//! (`wanted`); then `Gpu::mma` is set.

use ash::vk;
use std::collections::HashMap;
use std::sync::OnceLock;

/// KEYHOLE_MMA=0: the device enables nothing of the matrix units, and every product takes the
/// kernels it took before them.
pub fn wanted() -> bool {
    std::env::var_os("KEYHOLE_MMA").is_none_or(|v| v != "0")
}

/// Whether a long piece's experts by expert take the matrix units too: `KEYHOLE_MMA=dense` gives
/// them to the dense products alone (to compare).
pub fn experts() -> bool {
    std::env::var_os("KEYHOLE_MMA").is_none_or(|v| v != "dense")
}

static SHAPES: OnceLock<Vec<String>> = OnceLock::new();

/// The products the device's matrix units offer, as the driver lists them (`offered` keeps them):
/// M x N x K, the types of A, B, C and the result, and the scope.
pub fn shapes() -> &'static [String] {
    SHAPES.get().map_or(&[], |v| v)
}

/// Whether the device offers what the kernels here use: VK_KHR_cooperative_matrix and its
/// feature, 16-bit floats in kernels, and products of 16 x 16 x 16 at a subgroup's scope of f16
/// into f32 and of int8 into int32.
pub fn offered(entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    unsafe {
        let names = instance.enumerate_device_extension_properties(physical).unwrap_or_default();
        if !names.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::cooperative_matrix::NAME)) {
            return false;
        }
        let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        {
            let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut matrices).push_next(&mut halves);
            instance.get_physical_device_features2(physical, &mut all);
        }
        if matrices.cooperative_matrix == 0 || halves.shader_float16 == 0 || halves.shader_int8 == 0 {
            return false;
        }
        let matrix_fns = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        let listed = matrix_fns.get_physical_device_cooperative_matrix_properties(physical).unwrap_or_default();
        let name = |t: vk::ComponentTypeKHR| match t {
            vk::ComponentTypeKHR::FLOAT16 => "f16",
            vk::ComponentTypeKHR::FLOAT32 => "f32",
            vk::ComponentTypeKHR::SINT8 => "i8",
            vk::ComponentTypeKHR::UINT8 => "u8",
            vk::ComponentTypeKHR::SINT32 => "i32",
            vk::ComponentTypeKHR::UINT32 => "u32",
            _ => "other",
        };
        let _ = SHAPES.set(
            listed
                .iter()
                .map(|p| format!("{}x{}x{} {} x {} + {} -> {}{} scope {}", p.m_size, p.n_size, p.k_size, name(p.a_type), name(p.b_type), name(p.c_type), name(p.result_type), if p.saturating_accumulation != 0 { " saturating" } else { "" }, p.scope.as_raw()))
                .collect(),
        );
        let has = |a: vk::ComponentTypeKHR, c: vk::ComponentTypeKHR| listed.iter().any(|p| (p.m_size, p.n_size, p.k_size) == (16, 16, 16) && p.a_type == a && p.b_type == a && p.c_type == c && p.result_type == c && p.scope == vk::ScopeKHR::SUBGROUP);
        has(vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32) && has(vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32)
    }
}

/// SPIR-V's numbers for what the emitter writes (the SPIR-V specification, unified, and
/// SPV_KHR_cooperative_matrix).
#[allow(dead_code)]
pub mod op {
    pub const EXTENSION: u32 = 10;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_COMPOSITE: u32 = 44;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const U_CONVERT: u32 = 113;
    pub const S_CONVERT: u32 = 114;
    pub const F_CONVERT: u32 = 115;
    pub const BITCAST: u32 = 124;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_SUB: u32 = 130;
    pub const F_SUB: u32 = 131;
    pub const I_MUL: u32 = 132;
    pub const F_MUL: u32 = 133;
    pub const U_DIV: u32 = 134;
    pub const U_MOD: u32 = 137;
    pub const MATRIX_TIMES_SCALAR: u32 = 143;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const I_EQUAL: u32 = 170;
    pub const I_NOT_EQUAL: u32 = 171;
    pub const U_GREATER_THAN: u32 = 172;
    pub const S_GREATER_THAN: u32 = 173;
    pub const U_LESS_THAN: u32 = 176;
    pub const S_LESS_THAN: u32 = 177;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_AND: u32 = 199;
    pub const BIT_FIELD_S_EXTRACT: u32 = 202;
    pub const BIT_FIELD_U_EXTRACT: u32 = 203;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const TYPE_COOPERATIVE_MATRIX: u32 = 4456;
    pub const COOPERATIVE_MATRIX_LOAD: u32 = 4457;
    pub const COOPERATIVE_MATRIX_STORE: u32 = 4458;
    pub const COOPERATIVE_MATRIX_MUL_ADD: u32 = 4459;
    pub const COOPERATIVE_MATRIX_LENGTH: u32 = 4460;
    pub const GROUP_NON_UNIFORM_U_MAX: u32 = 357;
    pub const GROUP_NON_UNIFORM_I_ADD: u32 = 349;
    pub const S_GREATER_THAN_EQUAL: u32 = 175;
    pub const LOGICAL_OR: u32 = 166;

    // GLSL.std.450's instructions.
    pub const GLSL_FMA: u32 = 50;
    pub const GLSL_U_MIN: u32 = 38;
    pub const GLSL_U_MAX: u32 = 41;
    pub const GLSL_S_MIN: u32 = 39;

    // Capabilities.
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const INT8: u32 = 39;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
    pub const COOPERATIVE_MATRIX: u32 = 6022;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;

    // Storage classes.
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const WORKGROUP: u32 = 4;
    pub const FUNCTION_CLASS: u32 = 7;
    pub const STORAGE_BUFFER: u32 = 12;

    // Decorations and built-ins.
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_SIZE: u32 = 36;
    pub const NUM_SUBGROUPS: u32 = 38;
    pub const SUBGROUP_ID: u32 = 40;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

    // Cooperative matrices: a use, a layout, and the operands of a product of integers.
    pub const USE_A: u32 = 0;
    pub const USE_B: u32 = 1;
    pub const USE_ACC: u32 = 2;
    pub const ROW_MAJOR: u32 = 0;
    pub const COLUMN_MAJOR: u32 = 1;
    pub const ALL_SIGNED: u32 = 0xf; // A, B, C and the result's components signed
}

/// A SPIR-V module of one compute kernel, written word by word: its types and constants made
/// once each, its function's variables at the start of its first block, its control flow as
/// SPIR-V's structured blocks (`when`, `repeat`).
pub struct Spv {
    bound: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    imports: Vec<u32>,
    notes: Vec<u32>,
    globals: Vec<u32>,
    locals: Vec<u32>,
    body: Vec<u32>,
    made: HashMap<Vec<u32>, u32>,
    inputs: Vec<u32>,
    main: u32,
    size: [u32; 3],
    vulkan: bool, // Vulkan's memory model in place of GLSL's (`vulkan_memory`)
}

fn put(out: &mut Vec<u32>, op: u32, args: &[u32]) {
    out.push(((args.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(args);
}

fn text(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Spv {
    /// A kernel of `size` threads a workgroup, with the capabilities `caps` beyond Shader.
    pub fn new(size: [u32; 3], caps: &[u32], extensions: &[&str]) -> Spv {
        let mut s = Spv { bound: 1, caps: vec![], exts: vec![], imports: vec![], notes: vec![], globals: vec![], locals: vec![], body: vec![], made: HashMap::new(), inputs: vec![], main: 0, size, vulkan: false };
        for &c in [op::SHADER].iter().chain(caps) {
            put(&mut s.caps, op::CAPABILITY, &[c]);
        }
        for e in extensions {
            put(&mut s.exts, op::EXTENSION, &text(e));
        }
        s.main = s.id();
        s
    }

    /// The module in Vulkan's memory model, which the shader compilers give a kernel with cooperative matrices.
    pub fn vulkan_memory(&mut self) {
        put(&mut self.caps, op::CAPABILITY, &[op::VULKAN_MEMORY_MODEL]);
        put(&mut self.exts, op::EXTENSION, &text("SPV_KHR_vulkan_memory_model"));
        self.vulkan = true;
    }

    pub fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// A type: `args` are its operands after its result.
    pub fn ty(&mut self, op: u32, args: &[u32]) -> u32 {
        let key = [&[op], args].concat();
        if let Some(&id) = self.made.get(&key) {
            return id;
        }
        let id = self.id();
        put(&mut self.globals, op, &[&[id], args].concat());
        self.made.insert(key, id);
        id
    }

    /// A constant of type `ty`: `args` are its operands after its result.
    pub fn konst(&mut self, op: u32, ty: u32, args: &[u32]) -> u32 {
        let key = [&[op | 0x8000_0000, ty], args].concat();
        if let Some(&id) = self.made.get(&key) {
            return id;
        }
        let id = self.id();
        put(&mut self.globals, op, &[&[ty, id], args].concat());
        self.made.insert(key, id);
        id
    }

    pub fn decorate(&mut self, target: u32, args: &[u32]) {
        put(&mut self.notes, op::DECORATE, &[&[target], args].concat());
    }

    pub fn void(&mut self) -> u32 {
        self.ty(op::TYPE_VOID, &[])
    }
    pub fn boolean(&mut self) -> u32 {
        self.ty(op::TYPE_BOOL, &[])
    }
    pub fn u32t(&mut self) -> u32 {
        self.ty(op::TYPE_INT, &[32, 0])
    }
    pub fn i32t(&mut self) -> u32 {
        self.ty(op::TYPE_INT, &[32, 1])
    }
    pub fn i8t(&mut self) -> u32 {
        self.ty(op::TYPE_INT, &[8, 1])
    }
    pub fn f32t(&mut self) -> u32 {
        self.ty(op::TYPE_FLOAT, &[32])
    }
    pub fn f16t(&mut self) -> u32 {
        self.ty(op::TYPE_FLOAT, &[16])
    }
    pub fn ptr(&mut self, class: u32, ty: u32) -> u32 {
        self.ty(op::TYPE_POINTER, &[class, ty])
    }
    pub fn cu(&mut self, v: u32) -> u32 {
        let t = self.u32t();
        self.konst(op::CONSTANT, t, &[v])
    }
    pub fn ci(&mut self, v: i32) -> u32 {
        let t = self.i32t();
        self.konst(op::CONSTANT, t, &[v as u32])
    }
    pub fn cf(&mut self, v: f32) -> u32 {
        let t = self.f32t();
        self.konst(op::CONSTANT, t, &[v.to_bits()])
    }

    /// The 16 x 16 cooperative matrix of `component` for `usage` (op::USE_A, USE_B, USE_ACC), at a
    /// subgroup's scope.
    pub fn mat(&mut self, component: u32, usage: u32) -> u32 {
        self.mat_of(component, 16, 16, usage)
    }

    /// `mat` of `rows` by `cols`.
    pub fn mat_of(&mut self, component: u32, rows: u32, cols: u32, usage: u32) -> u32 {
        let (scope, r, c, u) = (self.cu(3), self.cu(rows), self.cu(cols), self.cu(usage));
        self.ty(op::TYPE_COOPERATIVE_MATRIX, &[component, scope, r, c, u])
    }

    /// A matrix of type `mat` with every component `value` (a constant of its component type).
    pub fn fill(&mut self, mat: u32, value: u32) -> u32 {
        self.konst(op::CONSTANT_COMPOSITE, mat, &[value])
    }

    /// A built-in input of type `ty`.
    pub fn builtin(&mut self, ty: u32, which: u32) -> u32 {
        let p = self.ptr(op::INPUT, ty);
        let v = self.id();
        put(&mut self.globals, op::VARIABLE, &[p, v, op::INPUT]);
        self.decorate(v, &[op::BUILT_IN, which]);
        self.inputs.push(v);
        let ty_ = ty;
        self.load(ty_, v)
    }

    /// A storage buffer at `binding` of group 0: a run of `elem` (of `stride` bytes). Elements are
    /// reached with `at`.
    pub fn storage(&mut self, binding: u32, elem: u32, stride: u32) -> u32 {
        let arr = self.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        let block = self.ty(op::TYPE_STRUCT, &[arr]);
        if !self.notes_has(arr) {
            self.decorate(arr, &[op::ARRAY_STRIDE, stride]);
            self.decorate(block, &[op::BLOCK]);
            put(&mut self.notes, op::MEMBER_DECORATE, &[block, 0, op::OFFSET, 0]);
        }
        let p = self.ptr(op::STORAGE_BUFFER, block);
        let v = self.id();
        put(&mut self.globals, op::VARIABLE, &[p, v, op::STORAGE_BUFFER]);
        self.decorate(v, &[op::DESCRIPTOR_SET, 0]);
        self.decorate(v, &[op::BINDING, binding]);
        v
    }

    fn notes_has(&self, target: u32) -> bool {
        let mut i = 0;
        while i < self.notes.len() {
            let n = (self.notes[i] >> 16) as usize;
            if self.notes[i] & 0xffff == op::DECORATE && self.notes[i + 1] == target {
                return true;
            }
            i += n.max(1);
        }
        false
    }

    /// The uniform buffer at `binding` of group 0 holding four u32 (the engine's `Pos`): a pointer
    /// to each is `field`.
    pub fn uniform4(&mut self, binding: u32) -> u32 {
        let u = self.u32t();
        let block = self.ty(op::TYPE_STRUCT, &[u, u, u, u]);
        self.decorate(block, &[op::BLOCK]);
        for i in 0..4 {
            put(&mut self.notes, op::MEMBER_DECORATE, &[block, i, op::OFFSET, 4 * i]);
        }
        let p = self.ptr(op::UNIFORM, block);
        let v = self.id();
        put(&mut self.globals, op::VARIABLE, &[p, v, op::UNIFORM]);
        self.decorate(v, &[op::DESCRIPTOR_SET, 0]);
        self.decorate(v, &[op::BINDING, binding]);
        v
    }

    /// Field `i` of the uniform `v` of `uniform4`, loaded.
    pub fn field(&mut self, v: u32, i: u32) -> u32 {
        let u = self.u32t();
        let p = self.ptr(op::UNIFORM, u);
        let i = self.cu(i);
        let at = self.op(op::ACCESS_CHAIN, p, &[v, i]);
        self.load(u, at)
    }

    /// An array of `count` `elem` in workgroup memory.
    pub fn shared(&mut self, elem: u32, count: u32) -> u32 {
        let n = self.cu(count);
        let arr = self.ty(op::TYPE_ARRAY, &[elem, n]);
        let p = self.ptr(op::WORKGROUP, arr);
        let v = self.id();
        put(&mut self.globals, op::VARIABLE, &[p, v, op::WORKGROUP]);
        v
    }

    /// A variable of the function, of type `ty`.
    pub fn local(&mut self, ty: u32) -> u32 {
        let p = self.ptr(op::FUNCTION_CLASS, ty);
        let v = self.id();
        put(&mut self.locals, op::VARIABLE, &[p, v, op::FUNCTION_CLASS]);
        v
    }

    /// An instruction of the function with a result of type `ty`.
    pub fn op(&mut self, op: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        put(&mut self.body, op, &[&[ty, id], args].concat());
        id
    }

    /// An instruction of the function without a result.
    pub fn act(&mut self, op: u32, args: &[u32]) {
        put(&mut self.body, op, args);
    }

    pub fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        self.op(op::LOAD, ty, &[ptr])
    }
    pub fn store(&mut self, ptr: u32, value: u32) {
        self.act(op::STORE, &[ptr, value]);
    }

    /// A pointer to element `index` of the array `var` in `class` (a buffer of `storage`: its
    /// struct's member 0 first), whose elements are `elem`.
    pub fn at(&mut self, class: u32, elem: u32, var: u32, index: u32) -> u32 {
        let p = self.ptr(class, elem);
        if class == op::STORAGE_BUFFER {
            let zero = self.cu(0);
            self.op(op::ACCESS_CHAIN, p, &[var, zero, index])
        } else {
            self.op(op::ACCESS_CHAIN, p, &[var, index])
        }
    }

    pub fn iadd(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.op(op::I_ADD, t, &[a, b])
    }
    pub fn imul(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.op(op::I_MUL, t, &[a, b])
    }
    pub fn udiv(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.op(op::U_DIV, t, &[a, b])
    }
    pub fn umod(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.op(op::U_MOD, t, &[a, b])
    }
    pub fn ult(&mut self, a: u32, b: u32) -> u32 {
        let t = self.boolean();
        self.op(op::U_LESS_THAN, t, &[a, b])
    }
    pub fn ieq(&mut self, a: u32, b: u32) -> u32 {
        let t = self.boolean();
        self.op(op::I_EQUAL, t, &[a, b])
    }
    pub fn fadd(&mut self, a: u32, b: u32) -> u32 {
        let t = self.f32t();
        self.op(op::F_ADD, t, &[a, b])
    }
    pub fn fsub(&mut self, a: u32, b: u32) -> u32 {
        let t = self.f32t();
        self.op(op::F_SUB, t, &[a, b])
    }
    pub fn fmul(&mut self, a: u32, b: u32) -> u32 {
        let t = self.f32t();
        self.op(op::F_MUL, t, &[a, b])
    }
    pub fn bitcast(&mut self, ty: u32, v: u32) -> u32 {
        self.op(op::BITCAST, ty, &[v])
    }

    /// GLSL.std.450's instruction `which` with a result of type `ty`.
    pub fn glsl(&mut self, which: u32, ty: u32, args: &[u32]) -> u32 {
        let key = vec![op::EXT_INST_IMPORT];
        let set = match self.made.get(&key) {
            Some(&id) => id,
            None => {
                let id = self.id();
                put(&mut self.imports, op::EXT_INST_IMPORT, &[&[id][..], &text("GLSL.std.450")].concat());
                self.made.insert(key, id);
                id
            }
        };
        self.op(op::EXT_INST, ty, &[&[set, which][..], args].concat())
    }

    /// a b + c in f32, rounded once.
    pub fn fma(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let t = self.f32t();
        self.glsl(op::GLSL_FMA, t, &[a, b, c])
    }

    pub fn umin(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.glsl(op::GLSL_U_MIN, t, &[a, b])
    }

    pub fn umax(&mut self, a: u32, b: u32) -> u32 {
        let t = self.u32t();
        self.glsl(op::GLSL_U_MAX, t, &[a, b])
    }

    pub fn select(&mut self, ty: u32, cond: u32, yes: u32, no: u32) -> u32 {
        self.op(op::SELECT, ty, &[cond, yes, no])
    }

    pub fn and(&mut self, a: u32, b: u32) -> u32 {
        let t = self.boolean();
        self.op(op::LOGICAL_AND, t, &[a, b])
    }

    /// Bits `offset` to `offset + 8` of the u32 `v`, as a u32.
    pub fn byte(&mut self, v: u32, offset: u32) -> u32 {
        let (u, o, n) = (self.u32t(), self.cu(offset), self.cu(8));
        self.op(op::BIT_FIELD_U_EXTRACT, u, &[v, o, n])
    }

    /// A barrier of the workgroup's threads and its workgroup memory.
    pub fn barrier(&mut self) {
        let (wg, sem) = (self.cu(2), self.cu(0x108)); // Workgroup; AcquireRelease | WorkgroupMemory
        self.act(op::CONTROL_BARRIER, &[wg, wg, sem]);
    }

    fn label(&mut self, id: u32) {
        put(&mut self.body, op::LABEL, &[id]);
    }

    /// `then` where `cond` holds.
    pub fn when(&mut self, cond: u32, then: impl FnOnce(&mut Spv)) {
        let (yes, merge) = (self.id(), self.id());
        self.act(op::SELECTION_MERGE, &[merge, 0]);
        self.act(op::BRANCH_CONDITIONAL, &[cond, yes, merge]);
        self.label(yes);
        then(self);
        self.act(op::BRANCH, &[merge]);
        self.label(merge);
    }

    /// A loop: `check` gives the condition to go on, `body` the work, `next` the step.
    pub fn repeat(&mut self, check: impl FnOnce(&mut Spv) -> u32, body: impl FnOnce(&mut Spv), next: impl FnOnce(&mut Spv)) {
        let (head, test, work, step, merge) = (self.id(), self.id(), self.id(), self.id(), self.id());
        self.act(op::BRANCH, &[head]);
        self.label(head);
        self.act(op::LOOP_MERGE, &[merge, step, 0]);
        self.act(op::BRANCH, &[test]);
        self.label(test);
        let c = check(self);
        self.act(op::BRANCH_CONDITIONAL, &[c, work, merge]);
        self.label(work);
        body(self);
        self.act(op::BRANCH, &[step]);
        self.label(step);
        next(self);
        self.act(op::BRANCH, &[head]);
        self.label(merge);
    }

    /// A loop of `i` from `from` to below `to` by `by` (u32 values), `i` given to `body` loaded.
    pub fn range(&mut self, from: u32, to: u32, by: u32, body: impl FnOnce(&mut Spv, u32)) {
        let u = self.u32t();
        let i = self.local(u);
        self.store(i, from);
        self.repeat(
            |s| {
                let v = s.load(u, i);
                s.ult(v, to)
            },
            |s| {
                let v = s.load(u, i);
                body(s, v)
            },
            |s| {
                let v = s.load(u, i);
                let w = s.iadd(v, by);
                s.store(i, w)
            },
        );
    }

    /// A cooperative matrix of type `mat` from `ptr` (into an array), in `layout` with `stride`
    /// (a u32 value) elements between rows or columns.
    pub fn mload(&mut self, mat: u32, ptr: u32, layout: u32, stride: u32) -> u32 {
        let l = self.cu(layout);
        self.op(op::COOPERATIVE_MATRIX_LOAD, mat, &[ptr, l, stride])
    }

    pub fn mstore(&mut self, ptr: u32, m: u32, layout: u32, stride: u32) {
        let l = self.cu(layout);
        self.act(op::COOPERATIVE_MATRIX_STORE, &[ptr, m, l, stride]);
    }

    /// a b + c, with `operands` (op::ALL_SIGNED for integers, 0 for floats).
    pub fn mma(&mut self, result: u32, a: u32, b: u32, c: u32, operands: u32) -> u32 {
        if operands == 0 {
            self.op(op::COOPERATIVE_MATRIX_MUL_ADD, result, &[a, b, c])
        } else {
            self.op(op::COOPERATIVE_MATRIX_MUL_ADD, result, &[a, b, c, operands])
        }
    }

    /// The module's words: the header, then its sections in SPIR-V's order.
    pub fn finish(mut self) -> Vec<u32> {
        let void = self.void();
        let fty = self.ty(op::TYPE_FUNCTION, &[void]);
        let entry_label = self.id();
        let mut w = vec![0x0723_0203, 0x0001_0300, 0, 0, 0];
        w.extend(&self.caps);
        w.extend(&self.exts);
        w.extend(&self.imports);
        put(&mut w, op::MEMORY_MODEL, &[0, if self.vulkan { 3 } else { 1 }]); // Logical, GLSL450 (or Vulkan)
        put(&mut w, op::ENTRY_POINT, &[&[5, self.main][..], &text("main"), &self.inputs].concat()); // GLCompute
        put(&mut w, op::EXECUTION_MODE, &[self.main, 17, self.size[0], self.size[1], self.size[2]]); // LocalSize
        w.extend(&self.notes);
        w.extend(&self.globals);
        put(&mut w, op::FUNCTION, &[void, self.main, 0, fty]);
        put(&mut w, op::LABEL, &[entry_label]);
        w.extend(&self.locals);
        w.extend(&self.body);
        put(&mut w, op::RETURN, &[]);
        put(&mut w, op::FUNCTION_END, &[]);
        w[3] = self.bound;
        w
    }
}

/// kbench's check that the device's matrix units run kernels of these words (`kbench mma probe`):
/// one workgroup of 64 threads, from `inp` (u32 words) and into `out` (f32):
/// - out[0..256]: A B for f16 A and B, A as `inp[0..256]` row by row and B as `inp[256..512]`
///   column by column (f32, made f16), into f32;
/// - out[256..512]: the same of int8 A and B (`inp[512..768]`, `inp[768..1024]`, i32 values),
///   into int32, made f32;
/// - out[512..768]: (A B) d e + (A B) / 2 of the f16 product, d of a row (`inp[1024..1040]`,
///   loaded with a stride of 0 by columns) and e of a column (`inp[1040..1056]`, by rows):
///   whether a component-wise product of matrices and a load with a stride of 0 are taken;
/// - out[768..1024]: thread t's first four components of a matrix whose component (r, c) is
///   16 r + c, at 768 + 4 t;
/// - out[1024..1027]: the components a thread holds of an f32 matrix, the subgroup's size and
///   the workgroup's subgroups.
pub fn probe() -> Vec<u32> {
    let mut s = Spv::new([64, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h, i8t, i32t) = (s.u32t(), s.f32t(), s.f16t(), s.i8t(), s.i32t());
    let out = s.storage(0, f, 4);
    let inp = s.storage(1, u, 4);
    let lane = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let width = s.builtin(u, op::SUBGROUP_SIZE);
    let groups = s.builtin(u, op::NUM_SUBGROUPS);
    let (ah, bh) = (s.shared(h, 256), s.shared(h, 256));
    let (ai, bi) = (s.shared(i8t, 256), s.shared(i8t, 256));
    let (idx, dv, ev) = (s.shared(f, 256), s.shared(f, 16), s.shared(f, 16));
    // Each thread fills four of each table.
    for part in 0..4u32 {
        let off = s.cu(64 * part);
        let e = s.iadd(lane, off);
        let word = |s: &mut Spv, base: u32| {
            let b = s.cu(base);
            let k = s.iadd(e, b);
            let p = s.at(op::STORAGE_BUFFER, u, inp, k);
            s.load(u, p)
        };
        let wa = word(&mut s, 0);
        let fa = s.bitcast(f, wa);
        let ha = s.op(op::F_CONVERT, h, &[fa]);
        let p = s.at(op::WORKGROUP, h, ah, e);
        s.store(p, ha);
        let wb = word(&mut s, 256);
        let fb = s.bitcast(f, wb);
        let hb = s.op(op::F_CONVERT, h, &[fb]);
        let p = s.at(op::WORKGROUP, h, bh, e);
        s.store(p, hb);
        let wi = word(&mut s, 512);
        let ia = s.op(op::S_CONVERT, i8t, &[wi]);
        let p = s.at(op::WORKGROUP, i8t, ai, e);
        s.store(p, ia);
        let wj = word(&mut s, 768);
        let ib = s.op(op::S_CONVERT, i8t, &[wj]);
        let p = s.at(op::WORKGROUP, i8t, bi, e);
        s.store(p, ib);
        let fe = s.op(op::CONVERT_U_TO_F, f, &[e]);
        let p = s.at(op::WORKGROUP, f, idx, e);
        s.store(p, fe);
    }
    let c16 = s.cu(16);
    let small = s.ult(lane, c16);
    s.when(small, |s| {
        for (base, table) in [(1024u32, dv), (1040, ev)] {
            let b = s.cu(base);
            let k = s.iadd(lane, b);
            let p = s.at(op::STORAGE_BUFFER, u, inp, k);
            let w = s.load(u, p);
            let v = s.bitcast(f, w);
            let p = s.at(op::WORKGROUP, f, table, lane);
            s.store(p, v);
        }
    });
    s.barrier();
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let (mai, mbi, mci) = (s.mat(i8t, op::USE_A), s.mat(i8t, op::USE_B), s.mat(i32t, op::USE_ACC));
    let (zero, zeroi) = (s.cf(0.0), s.ci(0));
    let (cz, cizero) = (s.fill(mc, zero), s.fill(mci, zeroi));
    let (c0, c256, c512, c768) = (s.cu(0), s.cu(256), s.cu(512), s.cu(768));
    // The f16 product.
    let pa = s.at(op::WORKGROUP, h, ah, c0);
    let a = s.mload(ma, pa, op::ROW_MAJOR, c16);
    let pb = s.at(op::WORKGROUP, h, bh, c0);
    let b = s.mload(mb, pb, op::COLUMN_MAJOR, c16);
    let prod = s.mma(mc, a, b, cz, 0);
    let po = s.at(op::STORAGE_BUFFER, f, out, c0);
    s.mstore(po, prod, op::ROW_MAJOR, c16);
    // The int8 product.
    let pa = s.at(op::WORKGROUP, i8t, ai, c0);
    let a = s.mload(mai, pa, op::ROW_MAJOR, c16);
    let pb = s.at(op::WORKGROUP, i8t, bi, c0);
    let b = s.mload(mbi, pb, op::COLUMN_MAJOR, c16);
    let prodi = s.mma(mci, a, b, cizero, op::ALL_SIGNED);
    let prodf = s.op(op::CONVERT_S_TO_F, mc, &[prodi]);
    let po = s.at(op::STORAGE_BUFFER, f, out, c256);
    s.mstore(po, prodf, op::ROW_MAJOR, c16);
    // Scales by row and by column, loaded with a stride of 0, and products component by component.
    let pd = s.at(op::WORKGROUP, f, dv, c0);
    let d = s.mload(mc, pd, op::COLUMN_MAJOR, c0);
    let pe = s.at(op::WORKGROUP, f, ev, c0);
    let e = s.mload(mc, pe, op::ROW_MAJOR, c0);
    let pd = s.op(op::F_MUL, mc, &[prod, d]);
    let pde = s.op(op::F_MUL, mc, &[pd, e]);
    let half = s.cf(0.5);
    let ph = s.op(op::MATRIX_TIMES_SCALAR, mc, &[prod, half]);
    let g = s.op(op::F_ADD, mc, &[pde, ph]);
    let po = s.at(op::STORAGE_BUFFER, f, out, c512);
    s.mstore(po, g, op::ROW_MAJOR, c16);
    // Which components a thread holds.
    let pi = s.at(op::WORKGROUP, f, idx, c0);
    let m = s.mload(mc, pi, op::ROW_MAJOR, c16);
    let four = s.cu(4);
    let base = s.imul(lane, four);
    let base = s.iadd(base, c768);
    for j in 0..4u32 {
        let v = s.op(op::COMPOSITE_EXTRACT, f, &[m, j]);
        let cj = s.cu(j);
        let k = s.iadd(base, cj);
        let p = s.at(op::STORAGE_BUFFER, f, out, k);
        s.store(p, v);
    }
    let first = s.ieq(lane, c0);
    s.when(first, |s| {
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[mc]);
        for (slot, v) in [(1024u32, len), (1025, width), (1026, groups)] {
            let fv = s.op(op::CONVERT_U_TO_F, f, &[v]);
            let k = s.cu(slot);
            let p = s.at(op::STORAGE_BUFFER, f, out, k);
            s.store(p, fv);
        }
    });
    s.finish()
}

/// Whether this device runs the matrix units' kernels as they are written: a subgroup of WAVE
/// threads, each holding HELD components of a 16 x 16 matrix of 32-bit numbers, as `probe` reads
/// them on the device. The kernels write NaN where that is not so (another vendor's subgroups, or
/// another driver's), so `Gpu::new` turns the units off there and the engine keeps its kernels.
pub fn as_written(gpu: &crate::gpu::Gpu) -> bool {
    let kernel = gpu.spirv_kernel(&probe(), &[false, false]);
    let out = gpu.storage(1028 * 4);
    let inp = gpu.weights(&[0u8; 1056 * 4]);
    let bind = gpu.bind(&kernel, &[&out, &inp]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        crate::gpu::run(&mut pass, &kernel, &bind, (1, 1));
    }
    let mut got = [0f32; 1028];
    gpu.finish(encoder, &out, &gpu.staging(1028 * 4), &mut got);
    got[1024] == HELD as f32 && got[1025] == WAVE as f32
}

/// The subgroup's size the kernels are written for, and the components of a 16 x 16 matrix of
/// 32-bit numbers that each of its threads holds: what this PC's driver gives a kernel of these
/// (`kbench mma probe`). A kernel that finds another number writes NaN for every output.
pub const WAVE: u32 = 64;
pub const HELD: u32 = 4;
/// Threads a workgroup.
pub const THREADS: u32 = 256;

/// How a long piece's product is cut (`q8`): a workgroup takes `rt` rows and `pt` positions, and
/// each of its subgroups tiles of 16 x 16, `tr` along the rows and `tp` along the positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub rt: u32,
    pub pt: u32,
    pub tr: u32,
    pub tp: u32,
}

/// Runs of this many positions or more take the matrix units' kernels: 512, a prompt's long
/// pieces; steps, short runs and shorter pieces keep the kernels they had. KEYHOLE_MMA_FROM=N: N
/// (at least 9, past a short run), to check their arithmetic on a short prompt.
pub fn from() -> usize {
    static FROM: OnceLock<usize> = OnceLock::new();
    *FROM.get_or_init(|| std::env::var("KEYHOLE_MMA_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(9))
}

/// The source the engine's kernel maker (qwen4/open.rs `make`) takes for the matrix units' product
/// of a run's positions over `rows` rows of `cols` in `codes`, writing elements `at` on of a
/// position's row of `row` (`from_marker`).
pub fn marker(codes: Codes, rows: usize, cols: usize, row: usize, at: usize) -> String {
    format!("mma run {codes:?} {rows} {} {row} {at}", cols / 32)
}

/// The source the engine's kernel maker takes for the matrix units' product of an expert's
/// matrix by expert, `rows` rows of `cols` in `codes`, starting `at` words into the expert (vec4
/// for the K-quants), on the bindings of kernel `like` (qwen4_kernels::experts_many's, or
/// kquant_kernels::experts_many's).
pub fn marker_many(codes: Codes, at: usize, rows: usize, cols: usize, like: usize) -> String {
    format!("mma many {codes:?} {at} {rows} {} {like}", cols / 32)
}

/// The SPIR-V words of a `marker`'s or `marker_many`'s kernel, and the kernel whose bindings it
/// takes if it names one; None for any other source.
pub fn from_marker(source: &str) -> Option<(Vec<u32>, Option<usize>)> {
    if let Some(rest) = source.strip_prefix("mma many ") {
        let v: Vec<&str> = rest.split(' ').collect();
        let codes = codes_named(v[0])?;
        let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
        let (at, rows, blocks, like) = (n(1)?, n(2)?, n(3)?, n(4)?);
        let vec4 = matches!(codes, Codes::Iq4xs | Codes::Q4k | Codes::Q5k | Codes::Q6k);
        return Some((product(rows, blocks, MANY, codes, Rows::Expert { at, vec4 }, false), Some(like as usize)));
    }
    let v: Vec<&str> = source.strip_prefix("mma run ")?.split(' ').collect();
    let codes = codes_named(v[0])?;
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
    Some((product(n(1)?, n(2)?, SHAPE, codes, Rows::Run { row: n(3)?, at: n(4)? }, false), None))
}

/// The shape the engine takes for a run's products.
pub const SHAPE: Shape = Shape { rt: 64, pt: 64, tr: 2, tp: 2 };

/// The shape of the experts by expert: an expert's pairs in a piece are fewer than its positions,
/// and a narrower column computes fewer past its last pair.
pub const MANY: Shape = Shape { rt: 128, pt: 32, tr: 2, tp: 2 };

impl Shape {
    /// The workgroups for `rows` rows and `count` positions, as the engine dispatches a product's
    /// batch kernel: the positions in x, the rows' tiles in y and z, 256 a row of the grid.
    pub fn grid(&self, rows: usize, count: usize) -> [u32; 3] {
        let tiles = rows.div_ceil(self.rt as usize);
        [count.div_ceil(self.pt as usize) as u32, 256, tiles.div_ceil(256) as u32]
    }
}

/// How a product's weights are stored, a matrix as the engine lays it out: Q8_0 and IQ4_NL as
/// kernels::split (the codes of every row's blocks of 32, then the blocks' fp16 scales two to a
/// word), the K-quants as kquant_kernels::pack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Codes {
    /// Q8_0: a block's 32 int8 in 8 words.
    Q8,
    /// IQ4_NL: a block's 32 4-bit codes in 4 words, byte j holding weight j in its low nibble and
    /// weight 16 + j in its high one; a code's weight is its level (ggml's kvalues_iq4nl, -127 to
    /// 113: an int8).
    Iq4,
    /// IQ4_XS (kquant_kernels' split): every block of 256's codes (IQ4_NL's, 128 bytes), then the
    /// blocks' d, high scale bits and low scale bits (8 bytes); a unit of 32's scale is
    /// d (ls - 32) with its 6-bit ls.
    Iq4xs,
    /// Q4_K as the file stores it: blocks of 256 of d, dmin, 12 bytes of 6-bit scales and mins,
    /// 128 bytes of 4-bit codes; a unit of 32's weight is d sc q - dmin m.
    Q4k,
    /// Q5_K as the file stores it: Q4_K's, with 32 bytes of the codes' fifth bits before their low
    /// four (176 bytes a block of 256), q of 0 to 31.
    Q5k,
    /// Q6_K (kquant_kernels' split): every block of 256's low four bits of its codes (128 bytes),
    /// their two high bits (64 bytes) and its 16 int8 scales, then the blocks' d, two to a word; a
    /// weight is d sc (q - 32), q of 0 to 63, with a scale for every 16 weights.
    Q6k,
}

impl Codes {
    /// A K-quant packing's codes.
    pub fn of(kind: crate::kquants::Kq) -> Codes {
        use crate::kquants::Kq;
        match kind {
            Kq::Q4k => Codes::Q4k,
            Kq::Q5k => Codes::Q5k,
            Kq::Q6k => Codes::Q6k,
            Kq::Iq4xs => Codes::Iq4xs,
        }
    }
}

/// The codes `Codes`' Debug names.
fn codes_named(name: &str) -> Option<Codes> {
    [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k].into_iter().find(|c| format!("{c:?}") == name)
}

/// Which positions a workgroup takes, and whose matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rows {
    /// A run's positions in order, the run's length in the uniform's second word (binding 0): the
    /// bindings of the products' batch kernel (Pos, w, x, y); a position's outputs are elements
    /// `at` on of its row of `row` in y.
    Run { row: u32, at: u32 },
    /// A long piece's experts by expert (qwen4_kernels::experts_many's bindings: columns, w, x, y,
    /// xrow): workgroup column c takes up to `Shape::pt` (position, pick) pairs of one expert,
    /// columns[c] = (its matrices' first word in w, or vec4 if `vec4`, the column's first pair,
    /// its pairs, 0); a pair's input is row xrow[pair] of x, its output row `pair` of y; the
    /// matrix starts `at` words (or vec4) into the expert.
    Expert { at: u32, vec4: bool },
}

/// IQ4_NL's levels (ggml's kvalues_iq4nl).
const LEVELS: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// `product` of a run's positions over Q8_0 weights: the dense products of a long piece.
pub fn q8(rows: u32, blocks: u32, sh: Shape) -> Vec<u32> {
    product(rows, blocks, sh, Codes::Q8, Rows::Run { row: rows, at: 0 }, false)
}

/// vec4 of a row of x's block of 32 numbers made limbs (`limbs`): its four limbs' bytes, a limb
/// after the other (32 bytes each, the last signed), then its 2^-S and its Σx (f32), and two words
/// unused.
pub const RECORD: u32 = 9;

/// A block's 32 numbers of a row of x made limbs by `limbs`, ahead of the product: the arithmetic
/// `product` writes in its own loop when it makes them itself (left there word for word as the
/// engine's kernels have it), the same operations in the same order, so the same bits (`kbench mma
/// q8` and `kbench mma kq` compare every output).
struct BlockLimbs {
    /// Each of the thread's numbers' three low limbs (u32 values of 0 to 255) and its top one (an
    /// i32 of -128 to 127).
    bytes: Vec<[u32; 4]>,
    /// The block's 2^-S.
    down: u32,
    /// With `mins`, the block's Σx made from its limbs' integer sums.
    sum: Option<u32>,
}

/// The limbs of the numbers `xs` (f32) a thread holds of a block of 32, `per` threads of a cluster
/// of the subgroup holding the 32 between them: E, the largest exponent among the 32, S = 157 - E
/// (at most 126), each number's m = x 2^S made an int32 toward zero and cut into its four bytes; and
/// with `mins` the block's Σx: its limbs' integer sums over the 32 numbers, t = fma(f32(2^8 s3 +
/// s2), 2^16, f32(2^8 s1 + s0)), Σx = t 2^-S, every thread of the cluster with it.
fn block_limbs(s: &mut Spv, xs: &[u32], per: u32, mins: bool) -> BlockLimbs {
    let (u, i, f) = (s.u32t(), s.i32t(), s.f32t());
    let (c0, zero_i) = (s.cu(0), s.ci(0));
    let magnitude = s.cu(0x7fff_ffff);
    let mut most = c0;
    for &v in xs {
        let bits = s.bitcast(u, v);
        let bits = s.op(op::BITWISE_AND, u, &[bits, magnitude]);
        most = s.umax(most, bits);
    }
    if per > 1 {
        let (scope, cluster) = (s.cu(3), s.cu(per));
        most = s.op(op::GROUP_NON_UNIFORM_U_MAX, u, &[scope, 3, most, cluster]); // ClusteredReduce
    }
    let c23 = s.cu(23);
    let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[most, c23]);
    let top = s.bitcast(i, top);
    let k157 = s.ci(157);
    let shift = s.op(op::I_SUB, i, &[k157, top]);
    let k126 = s.ci(126);
    let boolean = s.boolean();
    let over = s.op(op::S_GREATER_THAN, boolean, &[shift, k126]);
    let shift = s.select(i, over, k126, shift);
    let k127 = s.ci(127);
    let up = s.op(op::I_ADD, i, &[shift, k127]);
    let up = s.op(op::SHIFT_LEFT_LOGICAL, i, &[up, c23]);
    let up = s.bitcast(f, up);
    let down = s.op(op::I_SUB, i, &[k127, shift]);
    let down = s.op(op::SHIFT_LEFT_LOGICAL, i, &[down, c23]);
    let down = s.bitcast(f, down);
    let c24 = s.cu(24);
    let mut sums = [c0, c0, c0, zero_i]; // the limbs' sums over the thread's numbers (Q4_K's minimums)
    let mut bytes = vec![];
    for &v in xs {
        let scaled = s.fmul(v, up);
        let m = s.op(op::CONVERT_F_TO_S, i, &[scaled]);
        let mu = s.bitcast(u, m);
        let mut four = [0; 4];
        for j in 0..3usize {
            four[j] = s.byte(mu, 8 * j as u32);
            if mins {
                sums[j] = s.iadd(sums[j], four[j]);
            }
        }
        four[3] = s.op(op::SHIFT_RIGHT_ARITHMETIC, i, &[m, c24]);
        if mins {
            sums[3] = s.op(op::I_ADD, i, &[sums[3], four[3]]);
        }
        bytes.push(four);
    }
    let sum = mins.then(|| {
        // A position's sum of the block's numbers, from its limbs' sums (exact integers) as its products are made.
        if per > 1 {
            let (scope, cluster) = (s.cu(3), s.cu(per));
            for (j, sum) in sums.iter_mut().enumerate() {
                let ty = if j == 3 { i } else { u };
                *sum = s.op(op::GROUP_NON_UNIFORM_I_ADD, ty, &[scope, 3, *sum, cluster]);
            }
        }
        let c8 = s.cu(8);
        let hi = s.op(op::SHIFT_LEFT_LOGICAL, i, &[sums[3], c8]);
        let s2 = s.bitcast(i, sums[2]);
        let hi = s.op(op::I_ADD, i, &[hi, s2]);
        let lo = s.op(op::SHIFT_LEFT_LOGICAL, u, &[sums[1], c8]);
        let lo = s.iadd(lo, sums[0]);
        let hi = s.op(op::CONVERT_S_TO_F, f, &[hi]);
        let lo = s.op(op::CONVERT_U_TO_F, f, &[lo]);
        let k16 = s.cf(65536.0);
        let t = s.fma(hi, k16, lo);
        s.fmul(t, down)
    });
    BlockLimbs { bytes, down, sum }
}

/// The limbs of rows of x ahead of the products that read them (`product` with `made`): for each
/// row below the uniform's second word (binding 0) of x [row][blocks * 32] in f32 (binding 1),
/// its blocks' records of RECORD vec4 into binding 2, each block's numbers made limbs as `product`
/// makes them (`block_limbs`), with Σx where `mins`. Eight threads a block, each of 4 numbers:
/// a workgroup takes 32 blocks, of one row (`blocks` of 32 or more: workgroup (r, g) row r's blocks
/// 32 g on) or of 32 / blocks rows (`limbs_grid`).
pub fn limbs(blocks: u32, mins: bool) -> Vec<u32> {
    assert!(blocks.is_multiple_of(32) || 32 % blocks == 0, "a workgroup's 32 blocks are whole rows or of one row");
    let mut s = Spv::new([THREADS, 1, 1], &[op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED], &[]);
    let (u, f) = (s.u32t(), s.f32t());
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let pp = s.uniform4(0);
    let x = s.storage(1, v4, 16);
    let out = s.storage(2, u, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let (c0, c1, c8) = (s.cu(0), s.cu(1), s.cu(8));
    let g = s.udiv(tid, c8);
    let part = s.umod(tid, c8);
    let (row, b) = if blocks >= 32 {
        let c32 = s.cu(32);
        let at = s.imul(gy, c32);
        (gx, s.iadd(at, g))
    } else {
        let (rows_c, blocks_c) = (s.cu(32 / blocks), s.cu(blocks));
        let r = s.imul(gx, rows_c);
        let within = s.udiv(g, blocks_c);
        (s.iadd(r, within), s.umod(g, blocks_c))
    };
    // A row past the run is made from the last one, and not written: every thread of a cluster is in it.
    let count = s.field(pp, 1);
    let last = s.op(op::I_SUB, u, &[count, c1]);
    let inside = s.ult(row, count);
    let row = s.umin(row, last);
    let blocks_c = s.cu(blocks);
    let rec = s.imul(row, blocks_c);
    let rec = s.iadd(rec, b);
    let at = s.imul(rec, c8);
    let at = s.iadd(at, part);
    let px = s.at(op::STORAGE_BUFFER, v4, x, at);
    let v = s.load(v4, px);
    let xs: Vec<u32> = (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, f, &[v, e])).collect();
    let made = block_limbs(&mut s, &xs, 8, mins);
    s.when(inside, |s| {
        // Limb j's word of the thread's four numbers, byte e from number e.
        let words = s.cu(RECORD * 4);
        let base = s.imul(rec, words);
        for j in 0..4usize {
            let mut word = c0;
            for (e, four) in made.bytes.iter().enumerate() {
                let byte = match j {
                    3 => {
                        let top = s.bitcast(u, four[3]);
                        let c255 = s.cu(255);
                        s.op(op::BITWISE_AND, u, &[top, c255])
                    }
                    _ => four[j],
                };
                let at = s.cu(8 * e as u32);
                let byte = s.op(op::SHIFT_LEFT_LOGICAL, u, &[byte, at]);
                word = s.op(op::BITWISE_OR, u, &[word, byte]);
            }
            let cj = s.cu(8 * j as u32);
            let at = s.iadd(base, cj);
            let at = s.iadd(at, part);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            s.store(po, word);
        }
        let lead = s.ieq(part, c0);
        s.when(lead, |s| {
            let c32 = s.cu(32);
            let at = s.iadd(base, c32);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            let down = s.bitcast(u, made.down);
            s.store(po, down);
            let c33 = s.cu(33);
            let at = s.iadd(base, c33);
            let po = s.at(op::STORAGE_BUFFER, u, out, at);
            let sum = match made.sum {
                Some(sum) => s.bitcast(u, sum),
                None => c0,
            };
            s.store(po, sum);
        });
    });
    s.finish()
}

/// `limbs`' workgroups for `count` rows of `blocks` blocks: x the rows (one a workgroup, or 32 /
/// blocks), y the row's groups of 32 blocks; and the rows a workgroup takes, as the engine's
/// grids give it (x = count / that).
pub fn limbs_grid(blocks: usize) -> (usize, u32) {
    if blocks >= 32 { (1, (blocks / 32) as u32) } else { (32 / blocks, 1) }
}

/// The product y = W x of a long piece on the matrix units, for `rows` rows of `blocks` blocks of
/// 32 weights (`codes`), x [position][blocks * 32] and y in f32, of a run's positions or of an
/// expert's pairs (`by`), each workgroup `sh.rt` rows and `sh.pt` positions or pairs.
///
/// The arithmetic: a weight is its block's scale d times an integer q of int8. A position's 32
/// numbers x of a block share one power of two: with E the largest exponent among them,
/// m = x 2^S, S = 157 - E (at most 126), is made an int32 (toward zero), so that |m| < 2^31: every
/// number within 2^-7 of the block's largest keeps all of its 24 bits, and a smaller one is cut at
/// 2^-31 of the largest. m's four bytes are four limbs, the top one signed:
/// m = l3 2^24 + l2 2^16 + l1 2^8 + l0. The matrix units sum q l over the block's 32 weights in int32, exactly and in
/// any order: s1 first, then 2^8 s1 + s0 in the same sum, and likewise 2^8 s3 + s2 (each below
/// 2^31). Then each output adds, block after block, in this order:
///   t = fma(f32(2^8 s3 + s2), 2^16, f32(2^8 s1 + s0))
///   y = fma(d, t 2^-S, y)
/// Q4_K and Q5_K then add fma(-dmin m, Σx, y), Σx the position's sum of the block's numbers made
/// from its limbs' integer sums; Q6_K, whose scales are of 16 weights, sums each half of the block
/// apart and adds the first half's, then the second's.
/// The same numbers in the same order whatever the tile, the workgroup or the number of
/// positions: a position's output has the same bits however many positions are computed with it.
/// Each block's numbers are asked of the memory while the block before is multiplied.
///
/// With `made`, x (binding 2) holds the limbs as `limbs` made them ahead, RECORD vec4 a row of x and
/// block, and the workgroup copies them in; without, it makes them itself from x, the arithmetic of
/// `block_limbs`, once for each tile of rows. The engine takes the kernels without: made ahead, the
/// largest products of Q8_0, Q4_K and Q5_K were 10 to 13% faster but those of Q6_K and IQ4_XS not,
/// some 2% of a read at most (results/qwen-read.md, "A long piece's products on the matrix units:
/// where the time goes").
pub fn product(rows: u32, blocks: u32, sh: Shape, codes: Codes, by: Rows, made: bool) -> Vec<u32> {
    let waves = THREADS / WAVE;
    let (wr, wp) = (sh.rt / (16 * sh.tr), sh.pt / (16 * sh.tp));
    assert!(wr * wp == waves && wr * 16 * sh.tr == sh.rt && wp * 16 * sh.tp == sh.pt, "a shape of four subgroups");
    let per = THREADS / sh.pt; // threads a position takes while its limbs are made
    let vals = 32 / per; // numbers of the block each of them takes
    let bw = match codes {
        Codes::Q8 | Codes::Q4k | Codes::Q5k | Codes::Q6k => 8,
        Codes::Iq4 | Codes::Iq4xs => 4,
    }; // words of a row's block of codes
    let sw = match codes {
        Codes::Q8 | Codes::Iq4 => 1,
        Codes::Iq4xs | Codes::Q6k => 2,
        Codes::Q4k | Codes::Q5k => 4,
    }; // words of a row's block's scales
    let nb = blocks / 8; // a K-quant row's blocks of 256
    let tables = matches!(codes, Codes::Iq4 | Codes::Iq4xs);
    let mins = matches!(codes, Codes::Q4k | Codes::Q5k);
    let halves = codes == Codes::Q6k; // a unit's halves of 16 weights have scales of their own
    assert!(per * sh.pt == THREADS && vals.is_multiple_of(4) && (sh.rt * bw).is_multiple_of(THREADS) && sh.rt <= THREADS);
    let (ast, lst) = (32u32, 32u32); // bytes between rows of the weights, between positions of a limb
    let mut s = Spv::new([THREADS, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let (i8t, u8t) = (s.i8t(), s.ty(op::TYPE_INT, &[8, 0]));
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let (pp, columns) = match by {
        Rows::Run { .. } => (s.uniform4(0), 0),
        Rows::Expert { .. } => (0, s.storage(0, u4, 16)),
    };
    let w = s.storage(1, u, 4);
    let x = s.storage(2, v4, 16);
    let y = s.storage(3, f, 4);
    let xrow = match by {
        Rows::Run { .. } => 0,
        Rows::Expert { .. } => s.storage(4, u, 4),
    };
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let aq = s.shared(i8t, sh.rt * ast);
    let limbs = [s.shared(u8t, sh.pt * lst), s.shared(u8t, sh.pt * lst), s.shared(u8t, sh.pt * lst), s.shared(i8t, sh.pt * lst)];
    let dl = s.shared(f, sh.rt * if halves { 2 } else { 1 }); // the rows' scales of the block (Q6_K's: of its first 16 weights, then of its last)
    let el = s.shared(f, sh.pt);
    let ix = s.shared(i, 256);
    let nl = if tables { s.shared(i, 16) } else { 0 };
    let ml = if mins { s.shared(f, sh.rt) } else { 0 }; // the rows' -dmin m of the block
    let sl = if mins { s.shared(f, sh.pt) } else { 0 }; // the positions' sums of x over the block
    let (ma, mbu, mbi, mc) = (s.mat(i8t, op::USE_A), s.mat(u8t, op::USE_B), s.mat(i8t, op::USE_B), s.mat(i, op::USE_ACC));
    let zero_i = s.ci(0);
    let zc = s.fill(mc, zero_i);
    let k256 = s.ci(256);
    let m256 = s.fill(mc, k256);
    let zero_f = s.cf(0.0);
    let nan = s.cf(f32::NAN);
    let (c0, c1, c8, c16) = (s.cu(0), s.cu(1), s.cu(8), s.cu(16));
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let gz = s.op(op::COMPOSITE_EXTRACT, u, &[group, 2]);
    let c256 = s.cu(256);
    let gz256 = s.imul(gz, c256);
    let tile = s.iadd(gy, gz256);
    let tiles = s.cu(rows.div_ceil(sh.rt));
    let live = s.ult(tile, tiles);
    // Variables of the function: each tile's outputs, and the next block's words as they come.
    let tw = (sh.tr * sh.tp) as usize;
    let tot: Vec<Vec<u32>> = (0..tw).map(|_| (0..HELD).map(|_| s.local(f)).collect()).collect();
    let wn = sh.rt * bw / THREADS; // code words a thread
    let next_w: Vec<u32> = (0..wn).map(|_| s.local(u)).collect();
    let next_h: Vec<u32> = (0..wn).filter(|_| matches!(codes, Codes::Q5k | Codes::Q6k)).map(|_| s.local(u)).collect(); // Q5_K's fifth bits (Q6_K's high two) of the same weights
    let next_d: Vec<u32> = (0..sw).map(|_| s.local(u)).collect();
    let next_x: Vec<u32> = (0..if made { sh.pt * 8 / THREADS } else { vals / 4 }).map(|_| s.local(v4)).collect(); // with `made`, the thread's chunks of the limbs
    let next_e = if made { s.local(v4) } else { 0 }; // with `made`, a position's 2^-S and Σx
    s.when(live, |s| {
        let rt_c = s.cu(sh.rt);
        let rbase = s.imul(tile, rt_c);
        let pt_c = s.cu(sh.pt);
        // The workgroup's positions: their first output row, how many, where the weights start, and
        // the row of x of its position p (`xrow_of`).
        let (first, count, base) = match by {
            Rows::Run { .. } => {
                let count = s.field(pp, 1);
                (s.imul(gx, pt_c), count, c0)
            }
            Rows::Expert { at, vec4 } => {
                let pc = s.at(op::STORAGE_BUFFER, u4, columns, gx);
                let column = s.load(u4, pc);
                let first = s.op(op::COMPOSITE_EXTRACT, u, &[column, 0]);
                let off = s.cu(at);
                let base = s.iadd(first, off);
                let base = if vec4 {
                    let c4 = s.cu(4);
                    s.imul(base, c4)
                } else {
                    base
                };
                (s.op(op::COMPOSITE_EXTRACT, u, &[column, 1]), s.op(op::COMPOSITE_EXTRACT, u, &[column, 2]), base)
            }
        };
        let wr_c = s.cu(wr);
        let wrow = s.umod(wave, wr_c);
        let wpos = s.udiv(wave, wr_c);
        // Where each component a thread holds sits in its tile, from a matrix whose component (r, c) is 16 r + c.
        let it = s.bitcast(i, tid);
        let p_ix = s.at(op::WORKGROUP, i, ix, tid);
        s.store(p_ix, it);
        if tables {
            let c16_ = s.cu(16);
            let few = s.ult(tid, c16_);
            s.when(few, |s| {
                let mut level = s.ci(LEVELS[15]);
                for (k, &v) in LEVELS.iter().enumerate().take(15).rev() {
                    let ck = s.cu(k as u32);
                    let is = s.ieq(tid, ck);
                    let cv = s.ci(v);
                    level = s.select(i, is, cv, level);
                }
                let pn = s.at(op::WORKGROUP, i, nl, tid);
                s.store(pn, level);
            });
        }
        s.barrier();
        let p0 = s.at(op::WORKGROUP, i, ix, c0);
        let m = s.mload(mc, p0, op::ROW_MAJOR, c16);
        let mut rr = vec![];
        let mut cc = vec![];
        for j in 0..HELD {
            let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, j]);
            let vu = s.bitcast(u, v);
            rr.push(s.udiv(vu, c16));
            cc.push(s.umod(vu, c16));
        }
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[mc]);
        let held = s.cu(HELD);
        let ok = s.ieq(len, held);
        for &v in tot.iter().flatten() {
            s.store(v, zero_f);
        }
        let blocks_c = s.cu(blocks);
        let last_row = s.cu(rows - 1);
        let last_block = s.cu(blocks - 1);
        let last_pos = s.op(op::I_SUB, u, &[count, c1]);
        let per_c = s.cu(per);
        let pl = s.udiv(tid, per_c);
        let part = s.umod(tid, per_c);
        // A position past the run (or the column) is computed again from the last one, and not written.
        let xr = match by {
            Rows::Run { .. } => {
                let p = s.iadd(first, pl);
                s.umin(p, last_pos)
            }
            Rows::Expert { .. } => {
                let pl_ = s.umin(pl, last_pos);
                let at = s.iadd(first, pl_);
                let px = s.at(op::STORAGE_BUFFER, u, xrow, at);
                s.load(u, px)
            }
        };
        let row4 = s.cu(blocks * 8);
        let xbase = s.imul(xr, row4);
        let q4 = s.cu(vals / 4);
        let pq = s.imul(part, q4);
        let xbase = s.iadd(xbase, pq);
        // With the limbs made ahead (`limbs`): the row of x of the workgroup's position p, as above; each thread's
        // chunks of 16 bytes of a block's records, all of one plane (the thread's quarter of the workgroup), and
        // where they go in it; and the record's 2^-S (and Σx) of position `tid` for the first pt threads.
        let row_of = |s: &mut Spv, p: u32| match by {
            Rows::Run { .. } => {
                let p = s.iadd(first, p);
                s.umin(p, last_pos)
            }
            Rows::Expert { .. } => {
                let p = s.umin(p, last_pos);
                let at = s.iadd(first, p);
                let px = s.at(op::STORAGE_BUFFER, u, xrow, at);
                s.load(u, px)
            }
        };
        let (mut made_at, mut chunk_at, mut e_at) = (vec![], vec![], c0);
        if made {
            let row9 = s.cu(blocks * RECORD);
            // A subgroup's plane, the same for all its threads, so that the copy's choice of plane is the
            // subgroup's and not a thread's: the subgroups and their threads cover the chunks once each.
            let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
            let plane = wave;
            let two = s.cu(2);
            let plane2 = s.imul(plane, two);
            for k in 0..sh.pt * 8 / THREADS {
                let ck = s.cu(WAVE * k);
                let ci = s.iadd(lane, ck);
                let p = s.udiv(ci, two);
                let half = s.umod(ci, two);
                let row = row_of(s, p);
                let at = s.imul(row, row9);
                let at = s.iadd(at, plane2);
                made_at.push(s.iadd(at, half));
                let c32 = s.cu(32);
                let at = s.imul(p, c32);
                let h16 = s.imul(half, c16);
                chunk_at.push((plane, s.iadd(at, h16)));
            }
            let pt_last = s.cu(sh.pt - 1);
            let p = s.umin(tid, pt_last);
            let row = row_of(s, p);
            let at = s.imul(row, row9);
            let c8_ = s.cu(8);
            e_at = s.iadd(at, c8_);
        }
        let row_words = s.cu(blocks * bw);
        let bw_c = s.cu(bw);
        let small = s.ult(tid, rt_c);
        let drow = s.iadd(rbase, tid);
        let drow = s.umin(drow, last_row);
        let blocks_n = s.cu(blocks);
        let dhalf0 = s.imul(drow, blocks_n);
        let scales = s.cu(rows * blocks * bw);
        let scales = s.iadd(scales, base);
        let (kb, nb_c) = (s.cu(match codes { Codes::Q5k => 44, Codes::Q6k => 52, _ => 36 }), s.cu(nb)); // a K-quant block's words (Q6_K's without d)
        let tails = s.cu(if halves { rows * nb * 52 } else { 0 }); // Q6_K's d, after every block's other words
        // A K-quant row's block of 256 that unit b is in, as its first word (Q4_K) or its number (IQ4_XS's tails).
        let block_of = |s: &mut Spv, r: u32, b: u32| {
            let rb = s.imul(r, nb_c);
            let b8 = s.udiv(b, c8);
            s.iadd(rb, b8)
        };
        // The words of block `b` this thread stages, asked of the memory into the variables.
        let fetch = |s: &mut Spv, b: u32| {
            let bb = s.imul(b, bw_c);
            for n in 0..wn {
                let off = s.cu(THREADS * n);
                let wi = s.iadd(tid, off);
                let row = s.udiv(wi, bw_c);
                let kw = s.umod(wi, bw_c);
                let r = s.iadd(rbase, row);
                let r = s.umin(r, last_row);
                let at = match codes {
                    Codes::Q4k | Codes::Q5k => {
                        // qs of the unit: 32 bytes from word 4 (Q4_K) or 12 (Q5_K) + 8 (unit % 8 / 2) of its
                        // block, the unit's nibble of each; Q5_K's fifth bits of the same weights in word 4 + kw.
                        let blk = block_of(s, r, b);
                        let at0 = s.imul(blk, kb);
                        let j = s.umod(b, c8);
                        let two = s.cu(2);
                        let g = s.udiv(j, two);
                        let g8 = s.imul(g, c8);
                        let c4 = s.cu(4);
                        if codes == Codes::Q5k {
                            let at = s.iadd(at0, c4);
                            let at = s.iadd(at, kw);
                            let at = s.iadd(at, base);
                            let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                            let word = s.load(u, pw);
                            s.store(next_h[n as usize], word);
                        }
                        let qs = s.cu(if codes == Codes::Q5k { 12 } else { 4 });
                        let at = s.iadd(at0, qs);
                        let at = s.iadd(at, g8);
                        s.iadd(at, kw)
                    }
                    Codes::Q6k => {
                        // ql of the unit: 32 bytes from word 16 (unit % 8 / 4) + 8 (unit % 2) of its block, the
                        // unit's nibble of each; qh, their two high bits, 32 bytes from word 32 + 8 (unit % 8 / 4).
                        let blk = block_of(s, r, b);
                        let at0 = s.imul(blk, kb);
                        let j = s.umod(b, c8);
                        let c4 = s.cu(4);
                        let half = s.udiv(j, c4);
                        let h8 = s.imul(half, c8);
                        let c32 = s.cu(32);
                        let at = s.iadd(at0, c32);
                        let at = s.iadd(at, h8);
                        let at = s.iadd(at, kw);
                        let at = s.iadd(at, base);
                        let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                        let word = s.load(u, pw);
                        s.store(next_h[n as usize], word);
                        let h16 = s.iadd(h8, h8);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let o8 = s.imul(odd, c8);
                        let at = s.iadd(at0, h16);
                        let at = s.iadd(at, o8);
                        s.iadd(at, kw)
                    }
                    _ => {
                        let rw = s.imul(r, row_words);
                        let at = s.iadd(rw, bb);
                        s.iadd(at, kw)
                    }
                };
                let at = s.iadd(at, base);
                let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                let word = s.load(u, pw);
                s.store(next_w[n as usize], word);
            }
            for k in 0..sw {
                let at = match codes {
                    Codes::Q8 | Codes::Iq4 => {
                        let half = s.iadd(dhalf0, b);
                        let two = s.cu(2);
                        let hw = s.udiv(half, two);
                        s.iadd(scales, hw)
                    }
                    Codes::Iq4xs => {
                        let blk = block_of(s, drow, b);
                        let two = s.cu(2);
                        let at = s.imul(blk, two);
                        let ck = s.cu(k);
                        let at = s.iadd(at, ck);
                        s.iadd(scales, at)
                    }
                    Codes::Q4k | Codes::Q5k => {
                        let blk = block_of(s, drow, b);
                        let at = s.imul(blk, kb);
                        let ck = s.cu(k);
                        let at = s.iadd(at, ck);
                        s.iadd(at, base)
                    }
                    Codes::Q6k => {
                        // The unit's scales, word 48 + 2 (unit % 8 / 4) + (unit % 4) / 2 of the block; then its d.
                        let blk = block_of(s, drow, b);
                        let two = s.cu(2);
                        let at = if k == 0 {
                            let at = s.imul(blk, kb);
                            let j = s.umod(b, c8);
                            let c4 = s.cu(4);
                            let half = s.udiv(j, c4);
                            let h2_ = s.imul(half, two);
                            let m = s.umod(j, c4);
                            let m2 = s.udiv(m, two);
                            let c48 = s.cu(48);
                            let at = s.iadd(at, c48);
                            let at = s.iadd(at, h2_);
                            s.iadd(at, m2)
                        } else {
                            let hw = s.udiv(blk, two);
                            s.iadd(tails, hw)
                        };
                        s.iadd(at, base)
                    }
                };
                let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                let word = s.load(u, pw);
                s.store(next_d[k as usize], word);
            }
            if made {
                let c9 = s.cu(RECORD);
                let b9 = s.imul(b, c9);
                for (k, &base) in made_at.iter().enumerate() {
                    let at = s.iadd(base, b9);
                    let px = s.at(op::STORAGE_BUFFER, v4, x, at);
                    let v = s.load(v4, px);
                    s.store(next_x[k], v);
                }
                let pt_c = s.cu(sh.pt);
                let few = s.ult(tid, pt_c);
                s.when(few, |s| {
                    let at = s.iadd(e_at, b9);
                    let px = s.at(op::STORAGE_BUFFER, v4, x, at);
                    let v = s.load(v4, px);
                    s.store(next_e, v);
                });
                return;
            }
            let b8 = s.imul(b, c8);
            let xb = s.iadd(xbase, b8);
            for k4 in 0..vals / 4 {
                let ck = s.cu(k4);
                let at = s.iadd(xb, ck);
                let px = s.at(op::STORAGE_BUFFER, v4, x, at);
                let v = s.load(v4, px);
                s.store(next_x[k4 as usize], v);
            }
        };
        fetch(s, c0);
        s.range(c0, blocks_c, c1, |s, b| {
            // The workgroup's weights of the block, as bytes.
            let ast_c = s.cu(ast);
            for n in 0..wn {
                let off = s.cu(THREADS * n);
                let wi = s.iadd(tid, off);
                let row = s.udiv(wi, bw_c);
                let kw = s.umod(wi, bw_c);
                let word = s.load(u, next_w[n as usize]);
                let dst = s.imul(row, ast_c);
                match codes {
                    Codes::Q8 => {
                        let wsigned = s.bitcast(i, word);
                        let c4 = s.cu(4);
                        let kw4 = s.imul(kw, c4);
                        let dst = s.iadd(dst, kw4);
                        for byte in 0..4u32 {
                            let (o, n8) = (s.cu(8 * byte), s.cu(8));
                            let q = s.op(op::BIT_FIELD_S_EXTRACT, i, &[wsigned, o, n8]);
                            let q8 = s.op(op::S_CONVERT, i8t, &[q]);
                            let cb = s.cu(byte);
                            let d = s.iadd(dst, cb);
                            let pd = s.at(op::WORKGROUP, i8t, aq, d);
                            s.store(pd, q8);
                        }
                    }
                    Codes::Q6k => {
                        // Of each byte: the unit's nibble (the high one for the last two units of a half of 128) and
                        // two high bits (bits 2 (unit % 4) of the byte of qh), less 32.
                        let c4 = s.cu(4);
                        let kw4 = s.imul(kw, c4);
                        let dst = s.iadd(dst, kw4);
                        let j = s.umod(b, c8);
                        let m = s.umod(j, c4);
                        let two = s.cu(2);
                        let hi = s.udiv(m, two);
                        let shift = s.imul(hi, c4);
                        let m2 = s.imul(m, two);
                        let high_word = s.load(u, next_h[n as usize]);
                        let k32 = s.ci(32);
                        for byte in 0..4u32 {
                            let o = s.cu(8 * byte);
                            let ol = s.iadd(o, shift);
                            let q = s.op(op::BIT_FIELD_U_EXTRACT, u, &[word, ol, c4]);
                            let oh = s.iadd(o, m2);
                            let top = s.op(op::BIT_FIELD_U_EXTRACT, u, &[high_word, oh, two]);
                            let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                            let q = s.op(op::BITWISE_OR, u, &[q, top]);
                            let q = s.bitcast(i, q);
                            let q = s.op(op::I_SUB, i, &[q, k32]);
                            let q8 = s.op(op::S_CONVERT, i8t, &[q]);
                            let cb = s.cu(byte);
                            let d = s.iadd(dst, cb);
                            let pd = s.at(op::WORKGROUP, i8t, aq, d);
                            s.store(pd, q8);
                        }
                    }
                    Codes::Q4k | Codes::Q5k => {
                        // The unit's nibble of each byte: of byte j, the low one for an even unit of the block, else
                        // the high; Q5_K's fifth bit, bit (unit % 8) of the byte of fifth bits of the same weight.
                        let c4 = s.cu(4);
                        let kw4 = s.imul(kw, c4);
                        let dst = s.iadd(dst, kw4);
                        let j = s.umod(b, c8);
                        let one = s.cu(1);
                        let h = s.op(op::BITWISE_AND, u, &[j, one]);
                        let h4 = s.imul(h, c4);
                        let fifth = (codes == Codes::Q5k).then(|| s.load(u, next_h[n as usize]));
                        for byte in 0..4u32 {
                            let o = s.cu(8 * byte);
                            let o = s.iadd(o, h4);
                            let q = s.op(op::BIT_FIELD_U_EXTRACT, u, &[word, o, c4]);
                            let q = match fifth {
                                Some(hw) => {
                                    let o = s.cu(8 * byte);
                                    let o = s.iadd(o, j);
                                    let bit = s.op(op::BIT_FIELD_U_EXTRACT, u, &[hw, o, one]);
                                    let bit = s.op(op::SHIFT_LEFT_LOGICAL, u, &[bit, c4]);
                                    s.op(op::BITWISE_OR, u, &[q, bit])
                                }
                                None => q,
                            };
                            let q8 = s.op(op::U_CONVERT, i8t, &[q]);
                            let cb = s.cu(byte);
                            let d = s.iadd(dst, cb);
                            let pd = s.at(op::WORKGROUP, i8t, aq, d);
                            s.store(pd, q8);
                        }
                    }
                    Codes::Iq4 | Codes::Iq4xs => {
                        // Byte j of the block: weight j from its low nibble, weight 16 + j from its high one.
                        let c4 = s.cu(4);
                        let j0 = s.imul(kw, c4);
                        for byte in 0..4u32 {
                            for (nib, plus) in [(0u32, 0u32), (4, 16)] {
                                let (o, n4) = (s.cu(8 * byte + nib), s.cu(4));
                                let code = s.op(op::BIT_FIELD_U_EXTRACT, u, &[word, o, n4]);
                                let pn = s.at(op::WORKGROUP, i, nl, code);
                                let level = s.load(i, pn);
                                let q8 = s.op(op::S_CONVERT, i8t, &[level]);
                                let cb = s.cu(byte + plus);
                                let j = s.iadd(j0, cb);
                                let d = s.iadd(dst, j);
                                let pd = s.at(op::WORKGROUP, i8t, aq, d);
                                s.store(pd, q8);
                            }
                        }
                    }
                }
            }
            // The rows' scales of the block.
            s.when(small, |s| {
                let words: Vec<u32> = next_d.iter().map(|&v| s.load(u, v)).collect();
                let pair = s.bitcast(h2, words[0]);
                let lo = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 0]);
                let hi = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 1]);
                let two = s.cu(2);
                let j = s.umod(b, c8); // the unit's place in a K-quant block of 256
                let d = match codes {
                    Codes::Q8 | Codes::Iq4 => {
                        let half = s.iadd(dhalf0, b);
                        let odd = s.umod(half, two);
                        let odd = s.ieq(odd, c1);
                        let d = s.select(h, odd, hi, lo);
                        s.op(op::F_CONVERT, f, &[d])
                    }
                    Codes::Iq4xs => {
                        // ls = ((scales_l[j / 2] >> 4 (j % 2)) & 15) | (((scales_h >> 2 j) & 3) << 4); d (ls - 32).
                        let d = s.op(op::F_CONVERT, f, &[lo]);
                        let c16_ = s.cu(16);
                        let high = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[words[0], c16_]);
                        let half_j = s.udiv(j, two);
                        let at = s.imul(half_j, c8);
                        let low_byte = s.op(op::BIT_FIELD_U_EXTRACT, u, &[words[1], at, c8]);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let c4 = s.cu(4);
                        let at = s.imul(odd, c4);
                        let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[low_byte, at, c4]);
                        let at = s.imul(j, two);
                        let top = s.op(op::BIT_FIELD_U_EXTRACT, u, &[high, at, two]);
                        let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                        let ls = s.op(op::BITWISE_OR, u, &[low, top]);
                        let ls = s.bitcast(i, ls);
                        let k32 = s.ci(32);
                        let ls = s.op(op::I_SUB, i, &[ls, k32]);
                        let ls = s.op(op::CONVERT_S_TO_F, f, &[ls]);
                        s.fmul(d, ls)
                    }
                    Codes::Q4k | Codes::Q5k => {
                        // ggml's get_scale_min_k4 for unit j of the block's 12 bytes of scales.
                        let d = s.op(op::F_CONVERT, f, &[lo]);
                        let dmin = s.op(op::F_CONVERT, f, &[hi]);
                        let byte = |s: &mut Spv, k: u32| {
                            let c4 = s.cu(4);
                            let w = s.udiv(k, c4);
                            let first = s.ult(w, c1);
                            let second = s.ult(w, two);
                            let pick = s.select(u, second, words[2], words[3]);
                            let pick = s.select(u, first, words[1], pick);
                            let at = s.umod(k, c4);
                            let at = s.imul(at, c8);
                            s.op(op::BIT_FIELD_U_EXTRACT, u, &[pick, at, c8])
                        };
                        let c4 = s.cu(4);
                        let j4 = s.iadd(j, c4);
                        let three = s.cu(3);
                        let jl = s.op(op::BITWISE_AND, u, &[j, three]);
                        let a = byte(s, j);
                        let bq = byte(s, j4);
                        let c = byte(s, jl);
                        let low = s.ult(j, c4);
                        let (k63, k15, c6) = (s.cu(63), s.cu(15), s.cu(6));
                        let sc_low = s.op(op::BITWISE_AND, u, &[a, k63]);
                        let m_low = s.op(op::BITWISE_AND, u, &[bq, k63]);
                        let b15 = s.op(op::BITWISE_AND, u, &[bq, k15]);
                        let c_hi = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[c, c6]);
                        let c_hi = s.op(op::SHIFT_LEFT_LOGICAL, u, &[c_hi, c4]);
                        let sc_high = s.op(op::BITWISE_OR, u, &[b15, c_hi]);
                        let b_top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[bq, c4]);
                        let a_hi = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, c6]);
                        let a_hi = s.op(op::SHIFT_LEFT_LOGICAL, u, &[a_hi, c4]);
                        let m_high = s.op(op::BITWISE_OR, u, &[b_top, a_hi]);
                        let sc = s.select(u, low, sc_low, sc_high);
                        let m = s.select(u, low, m_low, m_high);
                        let sc = s.op(op::CONVERT_U_TO_F, f, &[sc]);
                        let m = s.op(op::CONVERT_U_TO_F, f, &[m]);
                        let dm = s.fmul(dmin, m);
                        let neg = s.cf(-1.0);
                        let dm = s.fmul(dm, neg);
                        let pm = s.at(op::WORKGROUP, f, ml, tid);
                        s.store(pm, dm);
                        s.fmul(d, sc)
                    }
                    Codes::Q6k => {
                        // d sc for the unit's first 16 weights and for its last: the word's int8 scales 2 (unit % 2) and the next.
                        let pair_d = s.bitcast(h2, words[1]);
                        let blk = block_of(s, drow, b);
                        let odd_b = s.umod(blk, two);
                        let odd_b = s.ieq(odd_b, c1);
                        let dlo = s.op(op::COMPOSITE_EXTRACT, h, &[pair_d, 0]);
                        let dhi = s.op(op::COMPOSITE_EXTRACT, h, &[pair_d, 1]);
                        let dh = s.select(h, odd_b, dhi, dlo);
                        let d = s.op(op::F_CONVERT, f, &[dh]);
                        let odd = s.op(op::BITWISE_AND, u, &[j, c1]);
                        let c16_ = s.cu(16);
                        let at = s.imul(odd, c16_);
                        let ws = s.bitcast(i, words[0]);
                        let sa = s.op(op::BIT_FIELD_S_EXTRACT, i, &[ws, at, c8]);
                        let at8 = s.iadd(at, c8);
                        let sb = s.op(op::BIT_FIELD_S_EXTRACT, i, &[ws, at8, c8]);
                        let sa = s.op(op::CONVERT_S_TO_F, f, &[sa]);
                        let sb = s.op(op::CONVERT_S_TO_F, f, &[sb]);
                        let db = s.fmul(d, sb);
                        let at = s.iadd(tid, rt_c);
                        let pd = s.at(op::WORKGROUP, f, dl, at);
                        s.store(pd, db);
                        s.fmul(d, sa)
                    }
                };
                let pd = s.at(op::WORKGROUP, f, dl, tid);
                s.store(pd, d);
            });
            let lst_c = if made {
                    // The positions' limbs of the block as `limbs` made them: each thread's chunks of 16 bytes into
                    // their plane, and the positions' 2^-S (and Σx) by the first pt threads.
                    for (k, &(plane, at)) in chunk_at.iter().enumerate() {
                        let v = s.load(v4, next_x[k]);
                        let words = s.bitcast(u4, v);
                        for (j, &table) in limbs.iter().enumerate() {
                            let cj = s.cu(j as u32);
                            let here = s.ieq(plane, cj);
                            let comp = if j == 3 { i8t } else { u8t };
                            s.when(here, |s| {
                                for wd in 0..4u32 {
                                    let word = s.op(op::COMPOSITE_EXTRACT, u, &[words, wd]);
                                    for e in 0..4u32 {
                                        let byte = s.byte(word, 8 * e);
                                        let l = s.op(op::U_CONVERT, comp, &[byte]);
                                        let ce = s.cu(4 * wd + e);
                                        let d = s.iadd(at, ce);
                                        let pl_ = s.at(op::WORKGROUP, comp, table, d);
                                        s.store(pl_, l);
                                    }
                                }
                            });
                        }
                    }
                    let pt_c = s.cu(sh.pt);
                    let few = s.ult(tid, pt_c);
                    s.when(few, |s| {
                        let v = s.load(v4, next_e);
                        let down = s.op(op::COMPOSITE_EXTRACT, f, &[v, 0]);
                        let pe = s.at(op::WORKGROUP, f, el, tid);
                        s.store(pe, down);
                        if mins {
                            let sum = s.op(op::COMPOSITE_EXTRACT, f, &[v, 1]);
                            let ps = s.at(op::WORKGROUP, f, sl, tid);
                            s.store(ps, sum);
                        }
                    });
                s.cu(lst)
            } else {
                // The positions' numbers of the block as limbs.
                let mut xs = vec![];
                for k4 in 0..vals / 4 {
                    let v = s.load(v4, next_x[k4 as usize]);
                    for e in 0..4 {
                        xs.push(s.op(op::COMPOSITE_EXTRACT, f, &[v, e]));
                    }
                }
                let magnitude = s.cu(0x7fff_ffff);
                let mut most = c0;
                for &v in &xs {
                    let bits = s.bitcast(u, v);
                    let bits = s.op(op::BITWISE_AND, u, &[bits, magnitude]);
                    most = s.umax(most, bits);
                }
                if per > 1 {
                    let (scope, cluster) = (s.cu(3), s.cu(per));
                    most = s.op(op::GROUP_NON_UNIFORM_U_MAX, u, &[scope, 3, most, cluster]); // ClusteredReduce
                }
                let c23 = s.cu(23);
                let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[most, c23]);
                let top = s.bitcast(i, top);
                let k157 = s.ci(157);
                let shift = s.op(op::I_SUB, i, &[k157, top]);
                let k126 = s.ci(126);
                let boolean = s.boolean();
                let over = s.op(op::S_GREATER_THAN, boolean, &[shift, k126]);
                let shift = s.select(i, over, k126, shift);
                let k127 = s.ci(127);
                let up = s.op(op::I_ADD, i, &[shift, k127]);
                let up = s.op(op::SHIFT_LEFT_LOGICAL, i, &[up, c23]);
                let up = s.bitcast(f, up);
                let down = s.op(op::I_SUB, i, &[k127, shift]);
                let down = s.op(op::SHIFT_LEFT_LOGICAL, i, &[down, c23]);
                let down = s.bitcast(f, down);
                let lead = s.ieq(part, c0);
                s.when(lead, |s| {
                    let pe = s.at(op::WORKGROUP, f, el, pl);
                    s.store(pe, down);
                });
                let lst_c = s.cu(lst);
                let vals_c = s.cu(vals);
                let dst = s.imul(pl, lst_c);
                let pv = s.imul(part, vals_c);
                let dst = s.iadd(dst, pv);
                let c24 = s.cu(24);
                let mut sums = [c0, c0, c0, zero_i]; // the limbs' sums over the thread's numbers (Q4_K's minimums)
                for (k, &v) in xs.iter().enumerate() {
                    let scaled = s.fmul(v, up);
                    let m = s.op(op::CONVERT_F_TO_S, i, &[scaled]);
                    let mu = s.bitcast(u, m);
                    let ck = s.cu(k as u32);
                    let d = s.iadd(dst, ck);
                    for j in 0..3u32 {
                        let byte = s.byte(mu, 8 * j);
                        let l = s.op(op::U_CONVERT, u8t, &[byte]);
                        let pl_ = s.at(op::WORKGROUP, u8t, limbs[j as usize], d);
                        s.store(pl_, l);
                        if mins {
                            sums[j as usize] = s.iadd(sums[j as usize], byte);
                        }
                    }
                    let topb = s.op(op::SHIFT_RIGHT_ARITHMETIC, i, &[m, c24]);
                    let l = s.op(op::S_CONVERT, i8t, &[topb]);
                    let pl_ = s.at(op::WORKGROUP, i8t, limbs[3], d);
                    s.store(pl_, l);
                    if mins {
                        sums[3] = s.op(op::I_ADD, i, &[sums[3], topb]);
                    }
                }
                if mins {
                    // A position's sum of the block's numbers, from its limbs' sums (exact integers) as its products are made.
                    if per > 1 {
                        let (scope, cluster) = (s.cu(3), s.cu(per));
                        for (j, sum) in sums.iter_mut().enumerate() {
                            let ty = if j == 3 { i } else { u };
                            *sum = s.op(op::GROUP_NON_UNIFORM_I_ADD, ty, &[scope, 3, *sum, cluster]);
                        }
                    }
                    let c8_ = s.cu(8);
                    let hi = s.op(op::SHIFT_LEFT_LOGICAL, i, &[sums[3], c8_]);
                    let s2 = s.bitcast(i, sums[2]);
                    let hi = s.op(op::I_ADD, i, &[hi, s2]);
                    let lo = s.op(op::SHIFT_LEFT_LOGICAL, u, &[sums[1], c8_]);
                    let lo = s.iadd(lo, sums[0]);
                    let hi = s.op(op::CONVERT_S_TO_F, f, &[hi]);
                    let lo = s.op(op::CONVERT_U_TO_F, f, &[lo]);
                    let k16 = s.cf(65536.0);
                    let t = s.fma(hi, k16, lo);
                    let sum = s.fmul(t, down);
                    s.when(lead, |s| {
                        let ps = s.at(op::WORKGROUP, f, sl, pl);
                        s.store(ps, sum);
                    });
                }
                lst_c
            };
            s.barrier();
            // The next block's words, asked for now and used after these products.
            let nb = s.iadd(b, c1);
            let nb = s.umin(nb, last_block);
            fetch(s, nb);
            // The subgroup's products of the block: its weights' tiles, two steps of 16 along it.
            let tr_c = s.cu(sh.tr);
            let tp_c = s.cu(sh.tp);
            let a: Vec<[u32; 2]> = (0..sh.tr)
                .map(|t| {
                    let rowt = s.imul(wrow, tr_c);
                    let tc = s.cu(t);
                    let rowt = s.iadd(rowt, tc);
                    let r16 = s.imul(rowt, c16);
                    let at = s.imul(r16, ast_c);
                    [0u32, 1].map(|ks| {
                        let k0 = s.cu(16 * ks);
                        let at = s.iadd(at, k0);
                        let pa = s.at(op::WORKGROUP, i8t, aq, at);
                        s.mload(ma, pa, op::ROW_MAJOR, ast_c)
                    })
                })
                .collect();
            // Each tile's two sums: limb 1 then limb 0, limb 3 then limb 2, 2^8 times the first before the second;
            // over both steps of 16, or (Q6_K) a pair for each.
            let sets: &[&[usize]] = if halves { &[&[0], &[1]] } else { &[&[0, 1]] };
            let mut pairs: Vec<Vec<[u32; 2]>> = vec![vec![[0, 0]; sets.len()]; tw];
            for q in 0..sh.tp {
                let post = s.imul(wpos, tp_c);
                let qc = s.cu(q);
                let post = s.iadd(post, qc);
                let p16 = s.imul(post, c16);
                let at0 = s.imul(p16, lst_c);
                let load = |s: &mut Spv, j: usize, ks: u32| {
                    let (comp, mat) = if j == 3 { (i8t, mbi) } else { (u8t, mbu) };
                    let k0 = s.cu(16 * ks);
                    let at = s.iadd(at0, k0);
                    let pb = s.at(op::WORKGROUP, comp, limbs[j], at);
                    s.mload(mat, pb, op::COLUMN_MAJOR, lst_c)
                };
                for (slot_j, (hi, lo)) in [(1usize, 0usize), (3, 2)].into_iter().enumerate() {
                    let bh = [load(s, hi, 0), load(s, hi, 1)];
                    let bl = [load(s, lo, 0), load(s, lo, 1)];
                    let flags_hi = if hi == 3 { op::ALL_SIGNED } else { 0xd };
                    for t in 0..sh.tr as usize {
                        for (set, steps) in sets.iter().enumerate() {
                            let mut sum = zc;
                            for &ks in steps.iter() {
                                sum = s.mma(mc, a[t][ks], bh[ks], sum, flags_hi);
                            }
                            sum = s.op(op::I_MUL, mc, &[sum, m256]);
                            for &ks in steps.iter() {
                                sum = s.mma(mc, a[t][ks], bl[ks], sum, 0xd);
                            }
                            pairs[t * sh.tp as usize + q as usize][set][slot_j] = sum;
                        }
                    }
                }
            }
            // The block's sums into the outputs.
            let k16 = s.cf(65536.0);
            let dv: Vec<Vec<Vec<u32>>> = (0..sets.len() as u32)
                .map(|set| {
                    (0..sh.tr)
                        .map(|t| {
                            let rowt = s.imul(wrow, tr_c);
                            let tc = s.cu(t);
                            let rowt = s.iadd(rowt, tc);
                            let r16 = s.imul(rowt, c16);
                            let r16 = s.iadd(r16, if set == 0 { c0 } else { rt_c });
                            (0..HELD as usize)
                                .map(|c| {
                                    let at = s.iadd(r16, rr[c]);
                                    let pd = s.at(op::WORKGROUP, f, dl, at);
                                    s.load(f, pd)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let ev: Vec<Vec<u32>> = (0..sh.tp)
                .map(|q| {
                    let post = s.imul(wpos, tp_c);
                    let qc = s.cu(q);
                    let post = s.iadd(post, qc);
                    let p16 = s.imul(post, c16);
                    (0..HELD as usize)
                        .map(|c| {
                            let at = s.iadd(p16, cc[c]);
                            let pe = s.at(op::WORKGROUP, f, el, at);
                            s.load(f, pe)
                        })
                        .collect()
                })
                .collect();
            // Q4_K's minimums: the rows' -dmin m and the positions' sums.
            let (mv, sv): (Vec<Vec<u32>>, Vec<Vec<u32>>) = if mins {
                let mv = (0..sh.tr)
                    .map(|t| {
                        let rowt = s.imul(wrow, tr_c);
                        let tc = s.cu(t);
                        let rowt = s.iadd(rowt, tc);
                        let r16 = s.imul(rowt, c16);
                        (0..HELD as usize)
                            .map(|c| {
                                let at = s.iadd(r16, rr[c]);
                                let pm = s.at(op::WORKGROUP, f, ml, at);
                                s.load(f, pm)
                            })
                            .collect()
                    })
                    .collect();
                let sv = (0..sh.tp)
                    .map(|q| {
                        let post = s.imul(wpos, tp_c);
                        let qc = s.cu(q);
                        let post = s.iadd(post, qc);
                        let p16 = s.imul(post, c16);
                        (0..HELD as usize)
                            .map(|c| {
                                let at = s.iadd(p16, cc[c]);
                                let ps = s.at(op::WORKGROUP, f, sl, at);
                                s.load(f, ps)
                            })
                            .collect()
                    })
                    .collect();
                (mv, sv)
            } else {
                (vec![], vec![])
            };
            for t in 0..sh.tr as usize {
                for q in 0..sh.tp as usize {
                    let slot = t * sh.tp as usize + q;
                    for c in 0..HELD as usize {
                        let mut after = s.load(f, tot[slot][c]);
                        for (set, sums) in pairs[slot].iter().enumerate() {
                            let low = s.op(op::COMPOSITE_EXTRACT, i, &[sums[0], c as u32]);
                            let high = s.op(op::COMPOSITE_EXTRACT, i, &[sums[1], c as u32]);
                            let low = s.op(op::CONVERT_S_TO_F, f, &[low]);
                            let high = s.op(op::CONVERT_S_TO_F, f, &[high]);
                            let t3 = s.fma(high, k16, low);
                            let scaled = s.fmul(t3, ev[q][c]);
                            after = s.fma(dv[set][t][c], scaled, after);
                        }
                        let after = if mins { s.fma(mv[t][c], sv[q][c], after) } else { after };
                        s.store(tot[slot][c], after);
                    }
                }
            }
            s.barrier();
        });
        // The outputs, each where it falls inside the rows and the run (or the column's pairs).
        let rows_c = s.cu(rows);
        for t in 0..sh.tr as usize {
            for q in 0..sh.tp as usize {
                let slot = t * sh.tp as usize + q;
                let tr_c = s.cu(sh.tr);
                let rowt = s.imul(wrow, tr_c);
                let tc = s.cu(t as u32);
                let rowt = s.iadd(rowt, tc);
                let r16 = s.imul(rowt, c16);
                let r0 = s.iadd(rbase, r16);
                let tp_c = s.cu(sh.tp);
                let post = s.imul(wpos, tp_c);
                let qc = s.cu(q as u32);
                let post = s.iadd(post, qc);
                let p16 = s.imul(post, c16);
                for c in 0..HELD as usize {
                    let r = s.iadd(r0, rr[c]);
                    let pos = s.iadd(p16, cc[c]); // within the workgroup's positions
                    let inr = s.ult(r, rows_c);
                    let p = s.iadd(first, pos);
                    let inp = match by {
                        Rows::Run { .. } => s.ult(p, count),
                        Rows::Expert { .. } => s.ult(pos, count),
                    };
                    let inside = s.and(inr, inp);
                    let v = s.load(f, tot[slot][c]);
                    let v = s.select(f, ok, v, nan);
                    s.when(inside, |s| {
                        let at = match by {
                            Rows::Run { row, at } => {
                                let (row_c, at_c) = (s.cu(row), s.cu(at));
                                let o = s.imul(p, row_c);
                                s.iadd(o, at_c)
                            }
                            Rows::Expert { .. } => s.imul(p, rows_c),
                        };
                        let at = s.iadd(at, r);
                        let py = s.at(op::STORAGE_BUFFER, f, y, at);
                        s.store(py, v);
                    });
                }
            }
        }
    });
    s.finish()
}

/// kbench's measure of the matrix units' own rate (`kbench mma rate`): each of a workgroup's
/// subgroups loads one A and one B of int8 (or f16 with `half`) from workgroup memory and runs
/// `rounds` rounds of `chains` independent products into int32 (f32) accumulators, then writes
/// one component of each into `out` (binding 0) so that nothing is left out.
pub fn rate(rounds: u32, chains: u32, half: bool) -> Vec<u32> {
    let mut s = Spv::new([THREADS, 1, 1], &[op::FLOAT16, op::INT8, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h, i8t) = (s.u32t(), s.i32t(), s.f32t(), s.f16t(), s.i8t());
    let out = s.storage(0, u, 4);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let (comp, acc_t) = if half { (h, f) } else { (i8t, i) };
    let table = s.shared(comp, 512);
    let (ma, mb, mc) = (s.mat(comp, op::USE_A), s.mat(comp, op::USE_B), s.mat(acc_t, op::USE_ACC));
    let zero = if half { s.cf(0.0) } else { s.ci(0) };
    let zc = s.fill(mc, zero);
    let flags = if half { 0 } else { op::ALL_SIGNED };
    let accs: Vec<u32> = (0..chains).map(|_| s.local(mc)).collect();
    let (c0, c1, c16, c256) = (s.cu(0), s.cu(1), s.cu(16), s.cu(256));
    let v = if half { s.konst(op::CONSTANT, h, &[0x3c00]) } else { s.konst(op::CONSTANT, i8t, &[1]) };
    let p = s.at(op::WORKGROUP, comp, table, tid);
    s.store(p, v);
    let t2 = s.iadd(tid, c256);
    let p = s.at(op::WORKGROUP, comp, table, t2);
    s.store(p, v);
    s.barrier();
    let pa = s.at(op::WORKGROUP, comp, table, c0);
    let a = s.mload(ma, pa, op::ROW_MAJOR, c16);
    let pb = s.at(op::WORKGROUP, comp, table, c256);
    let b = s.mload(mb, pb, op::COLUMN_MAJOR, c16);
    for &c in &accs {
        s.store(c, zc);
    }
    let n = s.cu(rounds);
    s.range(c0, n, c1, |s, _| {
        for &c in &accs {
            let before = s.load(mc, c);
            let after = s.mma(mc, a, b, before, flags);
            s.store(c, after);
        }
    });
    let mut total = c0;
    for &c in &accs {
        let m = s.load(mc, c);
        let e = s.op(op::COMPOSITE_EXTRACT, acc_t, &[m, 0]);
        let e = s.bitcast(u, e);
        total = s.iadd(total, e);
    }
    let po = s.at(op::STORAGE_BUFFER, u, out, tid);
    s.store(po, total);
    s.finish()
}

/// kbench's measure of units that multiply int8 at an inner size of their own (`kbench mma wide`): `rate`'s
/// kernel with A of 16 x `inner`, B of `inner` x 16 and the int32 sums of 16 x 16, on a device of kbench's
/// own, in Vulkan's memory model. Every word it writes is `rounds` x `chains` x `inner`, as A and B are ones.
pub fn rate_int8(rounds: u32, chains: u32, inner: u32) -> Vec<u32> {
    const NON_PRIVATE: u32 = 0x20; // a memory operand: other threads of the workgroup read or wrote it
    let mut s = Spv::new([256, 1, 1], &[op::INT8, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    s.vulkan_memory();
    let (u, i, i8t) = (s.u32t(), s.i32t(), s.i8t());
    let out = s.storage(0, u, 4);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let table = s.shared(i8t, 1024); // A in its first half, B in its second
    let (ma, mb, mc) = (s.mat_of(i8t, 16, inner, op::USE_A), s.mat_of(i8t, inner, 16, op::USE_B), s.mat_of(i, 16, 16, op::USE_ACC));
    let zero = s.ci(0);
    let zc = s.fill(mc, zero);
    let accs: Vec<u32> = (0..chains).map(|_| s.local(mc)).collect();
    let (c0, c1) = (s.cu(0), s.cu(1));
    let one = s.konst(op::CONSTANT, i8t, &[1]);
    for part in 0..4 {
        let from = s.cu(256 * part);
        let at = s.iadd(tid, from);
        let p = s.at(op::WORKGROUP, i8t, table, at);
        s.act(op::STORE, &[p, one, NON_PRIVATE]);
    }
    // AcquireRelease | WorkgroupMemory | MakeAvailable | MakeVisible
    let (wg, sem) = (s.cu(2), s.cu(0x6108));
    s.act(op::CONTROL_BARRIER, &[wg, wg, sem]);
    let (rows, columns, stride, half) = (s.cu(op::ROW_MAJOR), s.cu(op::COLUMN_MAJOR), s.cu(inner), s.cu(512));
    let pa = s.at(op::WORKGROUP, i8t, table, c0);
    let a = s.op(op::COOPERATIVE_MATRIX_LOAD, ma, &[pa, rows, stride, NON_PRIVATE]);
    let pb = s.at(op::WORKGROUP, i8t, table, half);
    let b = s.op(op::COOPERATIVE_MATRIX_LOAD, mb, &[pb, columns, stride, NON_PRIVATE]);
    for &c in &accs {
        s.store(c, zc);
    }
    let n = s.cu(rounds);
    s.range(c0, n, c1, |s, _| {
        for &c in &accs {
            let before = s.load(mc, c);
            let after = s.mma(mc, a, b, before, op::ALL_SIGNED);
            s.store(c, after);
        }
    });
    let mut total = c0;
    for &c in &accs {
        let m = s.load(mc, c);
        let e = s.op(op::COMPOSITE_EXTRACT, i, &[m, 0]);
        let e = s.bitcast(u, e);
        total = s.iadd(total, e);
    }
    let po = s.at(op::STORAGE_BUFFER, u, out, tid);
    s.store(po, total);
    s.finish()
}
