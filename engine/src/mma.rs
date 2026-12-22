//! The card's matrix units (VK_KHR_cooperative_matrix) for a long piece's products.
//!
//! wgpu's shader language cannot express a cooperative matrix, and no shader compiler is part of
//! the engine, so the kernels here are written as SPIR-V words by the engine's own code (`Spv`,
//! a small emitter of the few instructions they use) and handed to the device as they are
//! (`Gpu::spirv_kernel`, wgpu's SPIR-V passthrough). The device enables the extension, its
//! feature and 16-bit floats in kernels where it offers them (`offered`) and KEYHOLE_MMA is not 0
//! (`wanted`); then `Gpu::mma` is set.
//!
//! Two kinds of units take these kernels (`Units`): AMD's RDNA3, whose int8 products are of 16 x 16 x 16
//! in subgroups of 64 threads each holding 4 components of a 16 x 16 matrix of 32-bit numbers (`AMD`),
//! and those whose int8 products are of 16 x 16 x 32 in subgroups of 32 holding 8, as NVIDIA's list
//! them (`WIDE`). The arithmetic is the same on both, so each output has the same bits (`product`).
//!
//! On RDNA3's cards the shader computes most of a long piece's products faster than the units, in f32
//! (`floats`): `long_in` gives a load each product's kernel, on them or off them.

use ash::vk;
use std::collections::HashMap;
use std::sync::OnceLock;

/// KEYHOLE_MMA=0: the device enables nothing of the matrix units, and every product takes the
/// kernels it took before them.
pub fn wanted() -> bool {
    std::env::var_os("KEYHOLE_MMA").is_none_or(|v| v != "0")
}

/// KEYHOLE_MMA_MODEL=vulkan: the kernels of `WIDE`'s arrangement (`Units::at_once`) in Vulkan's memory model, which the
/// shader compilers give a kernel with cooperative matrices (and which `kbench mma wide`'s probe has), in place of GLSL's,
/// which AMD's kernels keep; the device then enables it. Either holds what the kernels do; a driver might take one alone.
pub fn vulkan_model() -> bool {
    std::env::var_os("KEYHOLE_MMA_MODEL").is_some_and(|v| v == "vulkan")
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

static INNER: OnceLock<u32> = OnceLock::new();

static REFUSED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Why the units were last found not to take (`offered`, `as_written`); false, for their callers to return.
pub fn refuse(why: &str) -> bool {
    *REFUSED.lock().unwrap_or_else(|e| e.into_inner()) = why.to_string();
    false
}

/// Why the device's units are not taken, where `offered` or `as_written` said why.
pub fn refused() -> Option<String> {
    Some(REFUSED.lock().unwrap_or_else(|e| e.into_inner()).clone()).filter(|why| !why.is_empty())
}

/// Whether KEYHOLE_MMA asks for the units by name (1, dense, all): then the load says why where they are not taken.
pub fn asked() -> bool {
    matches!(std::env::var("KEYHOLE_MMA").ok().as_deref(), Some("1" | "dense" | "all"))
}

/// The inner size of the int8 products `offered` found the device to have: 16 (AMD's units) or 32
/// (NVIDIA's); 16 before it looked.
pub fn inner() -> u32 {
    INNER.get().copied().unwrap_or(16)
}

/// The inner size `offered` found, where it found units these kernels take.
pub fn offered_inner() -> Option<u32> {
    INNER.get().copied()
}

/// Whether the device offers what the kernels here use: VK_KHR_cooperative_matrix and its
/// feature, 16-bit floats in kernels, and at a subgroup's scope products of 16 x 16 x 16 of f16
/// into f32 and either of int8 into int32 of 16 x 16 x 16 (`AMD`), or of int8 by int8 into int32 of
/// 16 x 16 x 32 (`WIDE`; `inner` says which).
pub fn offered(entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    unsafe {
        let names = instance.enumerate_device_extension_properties(physical).unwrap_or_default();
        if !names.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::cooperative_matrix::NAME)) {
            return refuse("the driver has no VK_KHR_cooperative_matrix");
        }
        let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        {
            let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut matrices).push_next(&mut halves);
            instance.get_physical_device_features2(physical, &mut all);
        }
        if matrices.cooperative_matrix == 0 || halves.shader_float16 == 0 || halves.shader_int8 == 0 {
            return refuse("the driver leaves out cooperative matrices, 16-bit floats or 8-bit integers in kernels");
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
        if has(vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32) && has(vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) {
            let _ = INNER.set(16);
            return true;
        }
        // Int8 products of 16 x 16 x 32 alone, as NVIDIA's units list them: int8 by int8 into int32 is all the kernels
        // take of them (`Units::signed`), what every driver of theirs lists.
        let wide = listed.iter().any(|p| (p.m_size, p.n_size, p.k_size) == (16, 16, 32) && p.a_type == vk::ComponentTypeKHR::SINT8 && p.b_type == vk::ComponentTypeKHR::SINT8 && p.c_type == vk::ComponentTypeKHR::SINT32 && p.result_type == vk::ComponentTypeKHR::SINT32 && p.scope == vk::ScopeKHR::SUBGROUP);
        if !wide {
            return refuse("the units list no int8 product of 16 x 16 x 16 into int32 with f16 into f32, nor of int8 by int8 of 16 x 16 x 32 into int32, at a subgroup's scope");
        }
        if !has(vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32) {
            return refuse("the units list no product of f16 of 16 x 16 x 16 into f32, which their probe takes");
        }
        if !wide_taken() {
            return refuse("units of 16 x 16 x 32 are taken only with KEYHOLE_MMA=1 (mma::WIDE_BY_DEFAULT is off)");
        }
        let _ = INNER.set(32);
        true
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
    pub const VECTOR_SHUFFLE: u32 = 79;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const U_CONVERT: u32 = 113;
    pub const S_CONVERT: u32 = 114;
    pub const F_CONVERT: u32 = 115;
    pub const BITCAST: u32 = 124;
    pub const F_NEGATE: u32 = 127;
    pub const I_ADD: u32 = 128;
    pub const F_ADD: u32 = 129;
    pub const I_SUB: u32 = 130;
    pub const F_SUB: u32 = 131;
    pub const I_MUL: u32 = 132;
    pub const F_MUL: u32 = 133;
    pub const U_DIV: u32 = 134;
    pub const F_DIV: u32 = 136;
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
    pub const BITWISE_XOR: u32 = 198;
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
    pub const LOGICAL_NOT: u32 = 168;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;

    // GLSL.std.450's instructions.
    pub const GLSL_FMA: u32 = 50;
    pub const GLSL_EXP: u32 = 27;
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
    pub const NUM_WORKGROUPS: u32 = 24;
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
    shared: std::collections::HashSet<u32>, // pointers into workgroup memory (`at`): in Vulkan's model, loads and stores through them say NonPrivatePointer
}

/// A memory operand: other threads of the workgroup read or write what this access does (Vulkan's memory model).
const NON_PRIVATE: u32 = 0x20;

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
        let mut s = Spv { bound: 1, caps: vec![], exts: vec![], imports: vec![], notes: vec![], globals: vec![], locals: vec![], body: vec![], made: HashMap::new(), inputs: vec![], main: 0, size, vulkan: false, shared: Default::default() };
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
        match self.through_shared(ptr) {
            true => self.op(op::LOAD, ty, &[ptr, NON_PRIVATE]),
            false => self.op(op::LOAD, ty, &[ptr]),
        }
    }
    pub fn store(&mut self, ptr: u32, value: u32) {
        match self.through_shared(ptr) {
            true => self.act(op::STORE, &[ptr, value, NON_PRIVATE]),
            false => self.act(op::STORE, &[ptr, value]),
        }
    }

    /// Whether an access through `ptr` is to workgroup memory in Vulkan's memory model, where other threads of the
    /// workgroup read what it writes (a NonPrivatePointer access); never in GLSL's.
    fn through_shared(&self, ptr: u32) -> bool {
        self.vulkan && self.shared.contains(&ptr)
    }

    /// A pointer to element `index` of the array `var` in `class` (a buffer of `storage`: its
    /// struct's member 0 first), whose elements are `elem`.
    pub fn at(&mut self, class: u32, elem: u32, var: u32, index: u32) -> u32 {
        let p = self.ptr(class, elem);
        if class == op::STORAGE_BUFFER {
            let zero = self.cu(0);
            self.op(op::ACCESS_CHAIN, p, &[var, zero, index])
        } else {
            let at = self.op(op::ACCESS_CHAIN, p, &[var, index]);
            if class == op::WORKGROUP {
                self.shared.insert(at);
            }
            at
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
    pub fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        let t = self.f32t();
        self.op(op::F_DIV, t, &[a, b])
    }
    pub fn fneg(&mut self, a: u32) -> u32 {
        let t = self.f32t();
        self.op(op::F_NEGATE, t, &[a])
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

    /// e to the power a in f32, as the device computes it for a kernel in the shader language (GLSL.std.450's Exp).
    pub fn exp(&mut self, a: u32) -> u32 {
        let t = self.f32t();
        self.glsl(op::GLSL_EXP, t, &[a])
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
        // Workgroup; AcquireRelease | WorkgroupMemory, and in Vulkan's model MakeAvailable | MakeVisible.
        let (wg, sem) = (self.cu(2), self.cu(if self.vulkan { 0x6108 } else { 0x108 }));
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
        match self.through_shared(ptr) {
            true => self.op(op::COOPERATIVE_MATRIX_LOAD, mat, &[ptr, l, stride, NON_PRIVATE]),
            false => self.op(op::COOPERATIVE_MATRIX_LOAD, mat, &[ptr, l, stride]),
        }
    }

    pub fn mstore(&mut self, ptr: u32, m: u32, layout: u32, stride: u32) {
        let l = self.cu(layout);
        match self.through_shared(ptr) {
            true => self.act(op::COOPERATIVE_MATRIX_STORE, &[ptr, m, l, stride, NON_PRIVATE]),
            false => self.act(op::COOPERATIVE_MATRIX_STORE, &[ptr, m, l, stride]),
        }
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

/// `probe` for units `units`: AMD's as it is, `WIDE`'s with an int8 product of 16 x 16 x 32 (`probe_wide`).
pub fn probe_on(units: Units) -> Vec<u32> {
    if units.inner == 32 { probe_wide(units) } else { probe() }
}

/// The words `probe_on(units)` reads from: 1,056 for AMD's units, 1,568 for `WIDE`'s.
pub fn probe_inputs(units: Units) -> usize {
    if units.inner == 32 { 1568 } else { 1056 }
}

/// `probe` for units whose int8 products are of 16 x 16 x 32 (`WIDE`), one workgroup of a subgroup of `units.wave`
/// threads: out[0..256] and out[512..768] as `probe`'s, d from `inp[1536..1552]` and e from `inp[1552..1568]`;
/// out[256..512] the int8 product of A of 16 x 32 (`inp[512..1024]`, row by row) and B of 32 x 16 (`inp[1024..1536]`,
/// column by column); out[768..1024]: thread t's `units.held` components of a matrix whose component (r, c) is 16 r + c,
/// at 768 + held t; out[1024..1027] as `probe`'s.
fn probe_wide(units: Units) -> Vec<u32> {
    let (wave, held) = (units.wave, units.held);
    let mut s = Spv::new([wave, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    if vulkan_model() {
        s.vulkan_memory();
    }
    let (u, f, h, i8t, i32t) = (s.u32t(), s.f32t(), s.f16t(), s.i8t(), s.i32t());
    let out = s.storage(0, f, 4);
    let inp = s.storage(1, u, 4);
    let lane = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let width = s.builtin(u, op::SUBGROUP_SIZE);
    let groups = s.builtin(u, op::NUM_SUBGROUPS);
    let (ah, bh) = (s.shared(h, 256), s.shared(h, 256));
    let (ai, bi) = (s.shared(i8t, 512), s.shared(i8t, 512));
    let (idx, dv, ev) = (s.shared(f, 256), s.shared(f, 16), s.shared(f, 16));
    let word = |s: &mut Spv, e: u32, base: u32| {
        let b = s.cu(base);
        let k = s.iadd(e, b);
        let p = s.at(op::STORAGE_BUFFER, u, inp, k);
        s.load(u, p)
    };
    // The f16 tables and the index matrix, 256 entries each; then the int8 tables, 512 each.
    for part in 0..256 / wave {
        let off = s.cu(wave * part);
        let e = s.iadd(lane, off);
        for (base, table) in [(0u32, ah), (256, bh)] {
            let w = word(&mut s, e, base);
            let fw = s.bitcast(f, w);
            let hw = s.op(op::F_CONVERT, h, &[fw]);
            let p = s.at(op::WORKGROUP, h, table, e);
            s.store(p, hw);
        }
        let fe = s.op(op::CONVERT_U_TO_F, f, &[e]);
        let p = s.at(op::WORKGROUP, f, idx, e);
        s.store(p, fe);
    }
    for part in 0..512 / wave {
        let off = s.cu(wave * part);
        let e = s.iadd(lane, off);
        for (base, table) in [(512u32, ai), (1024, bi)] {
            let w = word(&mut s, e, base);
            let b8 = s.op(op::S_CONVERT, i8t, &[w]);
            let p = s.at(op::WORKGROUP, i8t, table, e);
            s.store(p, b8);
        }
    }
    let c16 = s.cu(16);
    let small = s.ult(lane, c16);
    s.when(small, |s| {
        for (base, table) in [(1536u32, dv), (1552, ev)] {
            let w = word(s, lane, base);
            let v = s.bitcast(f, w);
            let p = s.at(op::WORKGROUP, f, table, lane);
            s.store(p, v);
        }
    });
    s.barrier();
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let (mai, mbi, mci) = (s.mat_of(i8t, 16, 32, op::USE_A), s.mat_of(i8t, 32, 16, op::USE_B), s.mat(i32t, op::USE_ACC));
    let (zero, zeroi) = (s.cf(0.0), s.ci(0));
    let (cz, cizero) = (s.fill(mc, zero), s.fill(mci, zeroi));
    let (c0, c32, c256, c512, c768) = (s.cu(0), s.cu(32), s.cu(256), s.cu(512), s.cu(768));
    // The f16 product.
    let pa = s.at(op::WORKGROUP, h, ah, c0);
    let a = s.mload(ma, pa, op::ROW_MAJOR, c16);
    let pb = s.at(op::WORKGROUP, h, bh, c0);
    let b = s.mload(mb, pb, op::COLUMN_MAJOR, c16);
    let prod = s.mma(mc, a, b, cz, 0);
    let po = s.at(op::STORAGE_BUFFER, f, out, c0);
    s.mstore(po, prod, op::ROW_MAJOR, c16);
    // The int8 product of 16 x 16 x 32.
    let pa = s.at(op::WORKGROUP, i8t, ai, c0);
    let a = s.mload(mai, pa, op::ROW_MAJOR, c32);
    let pb = s.at(op::WORKGROUP, i8t, bi, c0);
    let b = s.mload(mbi, pb, op::COLUMN_MAJOR, c32);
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
    let each = s.cu(held);
    let base = s.imul(lane, each);
    let base = s.iadd(base, c768);
    for j in 0..held {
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

/// Whether this device runs the matrix units' kernels as they are written: for the units `offered`
/// found (`inner`), a subgroup of `wave` threads, each holding `held` components of a 16 x 16 matrix
/// of 32-bit numbers, as `probe_on` reads them on the device (`AMD`'s 64 and 4, `WIDE`'s 32 and 8).
/// The kernels write NaN where that is not so (another vendor's subgroups, or another driver's), so
/// `Gpu::new` turns the units off there and the engine keeps its kernels. Where they are as written,
/// this process's `Way` is set: those units, and the shapes their products take (`choose`).
pub fn as_written(gpu: &crate::gpu::Gpu) -> bool {
    let units = if inner() == 32 { WIDE } else { AMD };
    if units.inner == 32 {
        // A workgroup of one subgroup is only one where the driver has subgroups of that size alone.
        let limits = gpu.device.limits();
        if (limits.min_subgroup_size, limits.max_subgroup_size) != (units.wave, units.wave) {
            return refuse(&format!("the driver's subgroups are of {} to {} threads, and the kernels for units of 16 x 16 x 32 are written for {} alone", limits.min_subgroup_size, limits.max_subgroup_size, units.wave));
        }
    }
    // A kernel the driver refuses (an error wgpu would end the program for) turns the units off; AMD's never was.
    let caught = units != AMD;
    if caught {
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);
    }
    let kernel = gpu.spirv_kernel(&probe_on(units), &[false, false]);
    let out = gpu.storage(1028 * 4);
    let inp = gpu.weights(&vec![0u8; probe_inputs(units) * 4]);
    let bind = gpu.bind(&kernel, &[&out, &inp]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        crate::gpu::run(&mut pass, &kernel, &bind, (1, 1));
    }
    let mut got = [0f32; 1028];
    gpu.finish(encoder, &out, &gpu.staging(1028 * 4), &mut got);
    if caught {
        let errors = [pollster::block_on(gpu.device.pop_error_scope()), pollster::block_on(gpu.device.pop_error_scope())];
        if let Some(e) = errors.iter().flatten().next() {
            eprintln!("the matrix units' probe was refused by the driver: {e}");
            return refuse(&format!("the driver refused the units' probe: {e}"));
        }
    }
    if got[1024] != units.held as f32 || got[1025] != units.wave as f32 {
        return refuse(&format!("the probe found subgroups of {} threads holding {} components of a 16 x 16 matrix, where the kernels are written for {} holding {}", got[1025], got[1024], units.wave, units.held));
    }
    // KEYHOLE_MMA_UNITS=wide on AMD's units: WIDE's arrangement of the same arithmetic (`WIDE_ON_AMD`), to check it here;
    // every output has the bits AMD's arrangement gives (kbench mma exact).
    let wide = units == AMD && std::env::var_os("KEYHOLE_MMA_UNITS").is_some_and(|v| v == "wide");
    let mut way = choose(if wide { WIDE_ON_AMD } else { units });
    // AMD's placed kernels for a run's products where the probe found each thread's components where they are written for
    // (thread t of 64 holds (4 j + t / 16, t % 16), out[768 + 4 t + j] = 16 r + c), unless KEYHOLE_MMA_PLACED=0 or
    // KEYHOLE_MMA_SHAPE names a shape for the engine's own kernels.
    if way.units == AMD && placed::wanted() {
        let places = (0..64usize).all(|t| (0..4usize).all(|j| got[768 + 4 * t + j] == (16 * (4 * j + t / 16) + t % 16) as f32));
        if places {
            way.placed = true;
            way.floats = floats::wanted(gpu.vendor, gpu.device_id);
            let floats = if way.floats { "; those the shader computes faster in f32, and K-quant experts, off them (KEYHOLE_MMA_FLOATS=0: on them)" } else { "" };
            eprintln!("the matrix units: a run's products in the kernels placed for AMD's threads (KEYHOLE_MMA_PLACED=0: the engine's own){floats}");
        } else {
            eprintln!("the matrix units' threads hold other components than AMD's placed kernels are written for: the engine's own kernels take a run's products");
        }
    }
    // Units other than AMD's are taken only once one product of every kind has given every output the CPU's bits
    // (`check::run`). KEYHOLE_MMA_CHECK=0: no check; 1: the check on AMD's units too; corrupt: with one input changed,
    // so that it refuses.
    let asked = std::env::var("KEYHOLE_MMA_CHECK").ok();
    if asked.as_deref() != Some("0") && (way.units != AMD || asked.is_some()) {
        match check::run(gpu, way, asked.as_deref() == Some("corrupt")) {
            Ok(line) => eprintln!("{line}"),
            Err(why) => {
                eprintln!("the matrix units' own check: {why}: they stay off");
                return refuse(&format!("their own check at the load: {why}"));
            }
        }
    }
    let _ = WAY.set(way);
    true
}

/// The subgroup's size the kernels are written for on AMD's units, and the components of a 16 x 16
/// matrix of 32-bit numbers that each of its threads holds: what this PC's driver gives a kernel of
/// these (`kbench mma probe`). A kernel that finds another number writes NaN for every output.
pub const WAVE: u32 = 64;
pub const HELD: u32 = 4;
/// Threads a workgroup of `limbs` (and of AMD's units' products in their shapes).
pub const THREADS: u32 = 256;

/// The matrix units a kernel is written for: the threads of a subgroup, the components of a 16 x 16
/// matrix of 32-bit numbers each of them holds, the inner size of an int8 product (16 or 32),
/// whether each tile's sums go into its outputs as soon as they are made, and whether every limb is
/// a signed byte, for units that multiply int8 by int8 alone (`product_on`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Units {
    pub wave: u32,
    pub held: u32,
    pub inner: u32,
    pub at_once: bool,
    pub signed: bool,
}

/// AMD's units (RDNA3, this PC's RX 7900 GRE): int8 products of 16 x 16 x 16, subgroups of 64 holding 4,
/// the low limbs unsigned (int8 by uint8).
pub const AMD: Units = Units { wave: WAVE, held: HELD, inner: 16, at_once: false, signed: false };

/// Units whose int8 products are of 16 x 16 x 32, in subgroups of 32 threads holding 8 components:
/// NVIDIA's, as an RTX 3090 and an RTX 3070 Laptop list them (results/rtx3090.md). Their products are of
/// int8 by int8 alone, which every list of theirs has (the laptop's driver 616.92 lists no int8 by uint8).
pub const WIDE: Units = Units { wave: 32, held: 8, inner: 32, at_once: true, signed: true };

/// `WIDE`'s kernels as AMD's units run them, two products of 16 x 16 x 16 for each of 16 x 16 x 32, int8 by
/// int8 alone: their arrangement checked on this PC's card against the CPU (`kbench mma exact`, and the engine
/// with KEYHOLE_MMA_UNITS=wide).
pub const WIDE_ON_AMD: Units = Units { at_once: true, signed: true, ..AMD };

/// The shapes `WIDE` units take unless KEYHOLE_MMA_SHAPE and KEYHOLE_MMA_MANY give others: a run's products and the experts
/// by expert. By the shape searches (`kbench mma shapes` on UD-IQ4_XS's products) of two cards: 64 x 64 with tiles of 2 x 1,
/// an RTX 3090's choice, where tiles of 2 x 2 took 20 to 23% longer from 512 positions on; on an RTX 3070 Laptop GPU, whose
/// choice was 2 x 2, it takes 0.4 to 1.7% longer. 128 x 32 with tiles of 2 x 2 for the experts, both cards' choice
/// (results/rtx3090.md, "The matrix units on the RTX 3090").
pub const WIDE_SHAPE: Shape = Shape { rt: 64, pt: 64, tr: 2, tp: 1 };
pub const WIDE_MANY: Shape = Shape { rt: 128, pt: 32, tr: 2, tp: 2 };

/// Whether `WIDE` units take a long piece's experts by expert also where the experts' row kernel reads
/// them (UD-IQ4_XS's, qwen4/quants.rs `by_rows`), unless KEYHOLE_MMA says otherwise (`over_rows`): on an RTX
/// 3070 Laptop GPU they took 1.12 us a pair in a long read for the row kernel's 1.51.
pub const WIDE_OVER_ROWS: bool = true;

/// Whether the engine takes `WIDE` units without being asked (KEYHOLE_MMA=0: never): where its own check at the load
/// gives every output the CPU's bits (`check::run`). On an RTX 3070 Laptop GPU a text of 8,192 tokens read at 549.53
/// and 550.67 tok/s with them for 391.90 without, every read the same numbers where the same experts are in VRAM.
pub const WIDE_BY_DEFAULT: bool = true;

/// Whether `WIDE` units are taken where the device has them (`offered`, which KEYHOLE_MMA=0 never reaches): as
/// WIDE_BY_DEFAULT says, or where KEYHOLE_MMA asks for them by name (`asked`).
fn wide_taken() -> bool {
    WIDE_BY_DEFAULT || asked()
}

/// The units of this process's device and the shapes their long products take: `as_written` sets it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub units: Units,
    /// A run's products (`Rows::Run`).
    pub dense: Shape,
    /// A long piece's experts by expert (`Rows::Expert`).
    pub many: Shape,
    /// Whether a run's products take the kernels written for the places of the components AMD's threads hold
    /// (`placed`), each product in its own shape (`placed::shape_for`), where `dense` names none.
    pub placed: bool,
    /// Whether the products of a long piece that the shader computes faster than these units take its kernels in f32
    /// (`floats`), and its K-quant experts by expert kquant_many's: where `placed`, on RDNA3's cards.
    pub floats: bool,
}

static WAY: OnceLock<Way> = OnceLock::new();

/// This process's `Way`: that of the device's units once `as_written` found them; AMD's units in the
/// engine's SHAPE and MANY where it did not (or before).
pub fn way() -> Way {
    *WAY.get_or_init(|| Way { units: AMD, dense: SHAPE, many: MANY, placed: false, floats: false })
}

/// The `Way` of units `units`: their shapes (subgroups of 64 threads AMD's, of 32 `WIDE`'s), or KEYHOLE_MMA_SHAPE's
/// and KEYHOLE_MMA_MANY's (rt,pt,tr,tp: rows and positions a workgroup, tiles of 16 x 16 a subgroup along each), on any
/// device.
pub fn choose(units: Units) -> Way {
    let (dense, many) = if units.wave == WAVE { (SHAPE, MANY) } else { (WIDE_SHAPE, WIDE_MANY) };
    let asked = |name: &str, default: Shape| match std::env::var(name) {
        Ok(v) => {
            let shape: Shape = v.parse().unwrap_or_else(|e| panic!("{name} is {v}: {e}"));
            if let Err(why) = shape.fits(units) {
                panic!("{name} is {v}: {why}");
            }
            shape
        }
        Err(_) => default,
    };
    Way { units, dense: asked("KEYHOLE_MMA_SHAPE", dense), many: asked("KEYHOLE_MMA_MANY", many), placed: false, floats: false }
}

/// Whether a long piece's experts by expert take the units also where the experts' row kernel would read them
/// (qwen4/open.rs): with KEYHOLE_MMA=all, yes; with KEYHOLE_MMA=dense, never (`experts`); else on `WIDE` units as
/// WIDE_OVER_ROWS says, and not on AMD's (UD-IQ4_XS's read was no faster there, results/qwen-read.md).
pub fn over_rows() -> bool {
    match std::env::var("KEYHOLE_MMA").ok().as_deref() {
        Some("all") => true,
        _ => way().units != AMD && WIDE_OVER_ROWS,
    }
}

/// How a long piece's product is cut (`q8`): a workgroup takes `rt` rows and `pt` positions, and
/// each of its subgroups tiles of 16 x 16, `tr` along the rows and `tp` along the positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub rt: u32,
    pub pt: u32,
    pub tr: u32,
    pub tp: u32,
}

/// Runs of this many positions or more take a long piece's kernels (`long_in`): 512; steps, short
/// runs and shorter pieces keep the kernels they had. KEYHOLE_MMA_FROM=N: N (at least 16, a column
/// of `floats`' kernels, which read no fewer positions), to check their arithmetic on a short prompt.
pub fn from() -> usize {
    static FROM: OnceLock<usize> = OnceLock::new();
    *FROM.get_or_init(|| std::env::var("KEYHOLE_MMA_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(16))
}

/// Pieces of this many positions or more take the units' kernels of the experts by expert: `from` on AMD's units; on
/// `WIDE` units WIDE_MANY_FROM, as their columns of an expert's pairs are mostly empty in shorter pieces (an RTX 3070
/// Laptop GPU: 1.93 us a pair for the read's kernels' 1.71 in pieces of 512, 1.36 for 1.55 in pieces of 1,024). With
/// KEYHOLE_MMA_FROM set, that; KEYHOLE_MMA_MANY_FROM=N: N.
pub fn many_from() -> usize {
    static FROM: OnceLock<usize> = OnceLock::new();
    *FROM.get_or_init(|| match std::env::var("KEYHOLE_MMA_MANY_FROM").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.max(9),
        None if std::env::var_os("KEYHOLE_MMA_FROM").is_some() || way().units == AMD => from(),
        None => WIDE_MANY_FROM.max(from()),
    })
}

/// `many_from` on `WIDE` units.
pub const WIDE_MANY_FROM: usize = 1024;

/// Parts of `WIDE`'s arrangement left out of the kernels written while `cut` says so, to time the rest (`kbench mma
/// parts`): their outputs are wrong. The epilogue: each output's int32 sums added as integers, without their conversions,
/// scales and f32 sums. The limbs: no input read, no limbs made.
pub const CUT_EPILOGUE: u8 = 1;
pub const CUT_LIMBS: u8 = 2;
/// The block loop's barriers (timing only, AMD's arrangement): the workgroup's subgroups then race.
pub const CUT_SYNC: u8 = 4;
/// The weights' loads and their staging (timing only, `placed`'s kernels).
pub const CUT_WEIGHTS: u8 = 8;
static CUT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The parts of `WIDE`'s arrangement the kernels written from now on leave out (`CUT_EPILOGUE`, `CUT_LIMBS`); 0: none.
pub fn cut(parts: u8) {
    CUT.store(parts, std::sync::atomic::Ordering::Relaxed);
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

/// The source the engine's kernel maker takes for a mixer's up product over `rows` rows (four streams' of a width) of
/// `cols` in `codes` with the mixer's output in one kernel, on AMD's units in the placed kernels' shape `sh`
/// (`placed::mixer`); `mixer_in` gives it where there is such a kernel.
fn marker_mixer(codes: Codes, rows: usize, cols: usize, sh: Shape) -> String {
    format!("mma mixer {codes:?} {rows} {} {sh}", cols / 32)
}

/// A mixer's up product with its output in one on the units (`marker_mixer`) and the shape of its kernel, as a load with
/// the placed kernels' shapes `asked` takes them: where AMD's placed kernels take a run's products (`way`) and the
/// shape of this product (`placed::shape_in`) has whole elements a workgroup; else None, and the product keeps its own
/// kernel with `combine` behind it.
pub fn mixer_in(asked: &placed::Asked, codes: Codes, rows: usize, cols: usize) -> Option<(String, Shape)> {
    let sh = placed::shape_in(asked, codes, rows as u32, (cols / 32) as u32);
    (way().placed && placed::mixes(sh, rows as u32)).then(|| (marker_mixer(codes, rows, cols, sh), sh))
}

/// A long piece's kernel of a product over `rows` rows of `cols` in `codes`, its rows from element `at` on of a position's
/// `row`, as a load with the placed kernels' shapes `asked` takes it: the shader's in f32 where the card takes this product
/// so (`Way::floats`, floats::rule), else the units' (`run_in`).
pub fn long_in(asked: &placed::Asked, codes: Codes, rows: usize, cols: usize, row: usize, at: usize) -> floats::Kernel {
    way().floats.then(|| floats::product(codes, rows, cols, row, at)).flatten().unwrap_or_else(|| {
        let (marker, shape) = run_in(asked, codes, rows, cols, row, at);
        ((marker, vec![]), [shape.pt, 256, rows.div_ceil(shape.rt as usize).div_ceil(256) as u32])
    })
}

/// A long piece's kernel of a mixer's up product over 4 `d` rows of `low` in `codes` with the mixer's output in one, taken
/// as `long_in` takes the product: in f32 (floats::mixer), else on the units, a K-quant's (`mixer_in`; a Q8_0 product there
/// keeps its own kernel with `combine` behind it).
pub fn long_mixer_in(asked: &placed::Asked, codes: Codes, d: usize, low: usize) -> Option<floats::Kernel> {
    way().floats.then(|| floats::mixer(codes, d, low)).flatten().or_else(|| {
        let (marker, shape) = mixer_in(asked, codes, 4 * d, low).filter(|_| codes.kq().is_some())?;
        Some(((marker, vec![]), [shape.pt, 256, (4 * d).div_ceil(shape.rt as usize).div_ceil(256) as u32]))
    })
}

/// Which bindings of a marker's kernel that names no other kernel's are uniform buffers (`Gpu::spirv_kernel`): the run's
/// uniform, then the weights, the input and the output, and for a mixer's kernel (`marker_mixer`) the normed streams.
pub fn uniforms(source: &str) -> &'static [bool] {
    if source.starts_with("mma mixer ") { &[true, false, false, false, false] } else { &[true, false, false, false] }
}

/// The SPIR-V words of a `marker`'s or `marker_many`'s kernel, and the kernel whose bindings it
/// takes if it names one; None for any other source. For this process's units, in their shapes (`way`).
pub fn from_marker(source: &str) -> Option<(Vec<u32>, Option<usize>)> {
    from_marker_on(source, way())
}

/// `from_marker` for the units and shapes of `way`.
pub fn from_marker_on(source: &str, way: Way) -> Option<(Vec<u32>, Option<usize>)> {
    if let Some(rest) = source.strip_prefix("mma many ") {
        let v: Vec<&str> = rest.split(' ').collect();
        let codes = codes_named(v[0])?;
        let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
        let (at, rows, blocks, like) = (n(1)?, n(2)?, n(3)?, n(4)?);
        let vec4 = matches!(codes, Codes::Iq4xs | Codes::Q4k | Codes::Q5k | Codes::Q6k);
        return Some((product_on(way.units, rows, blocks, way.many, codes, Rows::Expert { at, vec4 }, false), Some(like as usize)));
    }
    if let Some(rest) = source.strip_prefix("mma mixer ") {
        let v: Vec<&str> = rest.split(' ').collect();
        let codes = codes_named(v[0])?;
        let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
        let (rows, blocks) = (n(1)?, n(2)?);
        return Some((placed::mixer(rows, blocks, v.get(3)?.parse::<Shape>().ok()?, codes), None));
    }
    let v: Vec<&str> = source.strip_prefix("mma run ")?.split(' ').collect();
    let codes = codes_named(v[0])?;
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
    let (rows, blocks, row, at) = (n(1)?, n(2)?, n(3)?, n(4)?);
    if way.placed {
        // A shape after the marker's own words: a tune's for the product (`run_in`).
        let sh = match v.get(5) {
            Some(shape) => shape.parse::<Shape>().ok()?,
            None => placed::shape_for(codes, rows, blocks),
        };
        return Some((placed::product(rows, blocks, sh, codes, row, at, false), None));
    }
    Some((product_on(way.units, rows, blocks, way.dense, codes, Rows::Run { row, at }, false), None))
}

/// The shape of the kernel a `marker` of a run's product over `rows` rows of `cols` in `codes` gives (`from_marker`): the
/// rows and positions of its workgroups, which the engine's grid for it takes (`Shape::grid`).
pub fn run_shape(codes: Codes, rows: usize, cols: usize) -> Shape {
    let way = way();
    if way.placed { placed::shape_for(codes, rows as u32, (cols / 32) as u32) } else { way.dense }
}

/// A run's product's marker (`marker`) and the shape of its kernel (`run_shape`) as a load with the placed kernels' shapes
/// `asked` takes them (crate::tune::Set::placed): where AMD's placed kernels take a run's products and `asked` gives this
/// one another shape than `placed::shape_for` (`placed::shape_in`), the marker names it after its own words.
pub fn run_in(asked: &placed::Asked, codes: Codes, rows: usize, cols: usize, row: usize, at: usize) -> (String, Shape) {
    let (marker, rule) = (marker(codes, rows, cols, row, at), run_shape(codes, rows, cols));
    if !way().placed {
        return (marker, rule);
    }
    match placed::shape_in(asked, codes, rows as u32, (cols / 32) as u32) {
        sh if sh == rule => (marker, rule),
        sh => (format!("{marker} {sh}"), sh),
    }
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

    /// The threads of a workgroup of this shape on units `units`: a subgroup for each of its places of tr x tp tiles
    /// (256 for every shape of AMD's units the engine and kbench take).
    pub fn threads(&self, units: Units) -> u32 {
        units.wave * (self.rt / (16 * self.tr)) * (self.pt / (16 * self.tp))
    }

    /// Whether `product_on` writes kernels of this shape for units `units`, and if not why: rows and positions in
    /// whole tiles, at most 1,024 threads, 1, 2, 4 or 8 of them a position while its limbs are made, the block's code
    /// words shared evenly and a thread for each row's scales, and the workgroup's memory within 48 KB.
    pub fn fits(&self, units: Units) -> Result<(), String> {
        let Shape { rt, pt, tr, tp } = *self;
        if [rt, pt, tr, tp].contains(&0) || rt % (16 * tr) != 0 || pt % (16 * tp) != 0 {
            return Err("rows and positions a workgroup in whole tiles of 16, tr and tp of them a subgroup".into());
        }
        let threads = self.threads(units);
        if threads > 1024 {
            return Err(format!("{threads} threads a workgroup, more than 1,024"));
        }
        if threads % pt != 0 || ![1, 2, 4, 8].contains(&(threads / pt)) {
            return Err(format!("{threads} threads for {pt} positions: 1, 2, 4 or 8 a position"));
        }
        if (rt * 4) % threads != 0 || rt > threads {
            return Err(format!("{rt} rows for {threads} threads: every thread a code word of each 4 rows, and one a row's scales"));
        }
        let bytes = rt * 64 + 4 * pt * 32 + rt * 12 + pt * 8 + 1024 + 64;
        if bytes > 48 << 10 {
            return Err(format!("{bytes} bytes of workgroup memory, more than 48 KB"));
        }
        Ok(())
    }
}

/// A shape as KEYHOLE_MMA_SHAPE and KEYHOLE_MMA_MANY give it: rt,pt,tr,tp.
impl std::str::FromStr for Shape {
    type Err = String;
    fn from_str(v: &str) -> Result<Shape, String> {
        let n: Vec<u32> = v.split(',').map(|n| n.trim().parse::<u32>()).collect::<Result<_, _>>().map_err(|_| "four numbers by commas: rows and positions a workgroup, tiles a subgroup along each (128,64,2,2)".to_string())?;
        match n[..] {
            [rt, pt, tr, tp] => Ok(Shape { rt, pt, tr, tp }),
            _ => Err("four numbers by commas: rows and positions a workgroup, tiles a subgroup along each (128,64,2,2)".into()),
        }
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{},{},{},{}", self.rt, self.pt, self.tr, self.tp)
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
    /// Whether the units have codes for a packing: the four a fixed weight may be in (`Kq::DENSE`). The others are
    /// packings of the routed experts alone, which the shader's kernels compute.
    pub fn has(kind: crate::kquants::Kq) -> bool {
        crate::kquants::Kq::DENSE.contains(&kind)
    }

    /// A K-quant packing's codes (`has`).
    pub fn of(kind: crate::kquants::Kq) -> Codes {
        use crate::kquants::Kq;
        match kind {
            Kq::Q4k => Codes::Q4k,
            Kq::Q5k => Codes::Q5k,
            Kq::Q6k => Codes::Q6k,
            Kq::Iq4xs => Codes::Iq4xs,
            _ => panic!("{} is a packing of the routed experts alone: no product of a fixed weight, so none on the matrix units", kind.name()),
        }
    }

    /// The K-quant packing these codes are (`of`), or IQ4_XS; None of Q8_0's and IQ4_NL's.
    pub fn kq(self) -> Option<crate::kquants::Kq> {
        crate::kquants::Kq::DENSE.into_iter().find(|&kind| Codes::of(kind) == self)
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
///
/// This is AMD's units' kernel (`AMD`); `product_on` writes it for other units.
pub fn product(rows: u32, blocks: u32, sh: Shape, codes: Codes, by: Rows, made: bool) -> Vec<u32> {
    product_on(AMD, rows, blocks, sh, codes, by, made)
}

/// `product` for matrix units `units`, the same arithmetic in the same order, so every output the same bits:
/// - AMD's (an inner size of 16): each block's sums in two steps of 16, the words as they always were (the test
///   `amd_words_as_before`).
/// - `WIDE` units (an inner size of 32): each limb's sum over a block in one product of 16 x 16 x 32. Q6_K's two halves
///   of a block are summed apart as two products, each over its half's 16 weights and 16 zeros (its rows of weights in
///   workgroup memory 64 bytes apart, the zeros written once). Each tile's sums are added into its outputs as soon as
///   they are made, which keeps fewer of them in registers; an output's operations and their order are `product`'s.
///
/// A workgroup has a subgroup for each of its sh.rt / (16 sh.tr) x sh.pt / (16 sh.tp) places of tiles (`Shape::threads`).
pub fn product_on(units: Units, rows: u32, blocks: u32, sh: Shape, codes: Codes, by: Rows, made: bool) -> Vec<u32> {
    let (wr, wp) = (sh.rt / (16 * sh.tr), sh.pt / (16 * sh.tp));
    assert!(wr * 16 * sh.tr == sh.rt && wp * 16 * sh.tp == sh.pt, "a shape of whole tiles");
    let threads = sh.threads(units);
    let wide = units.at_once; // WIDE's arrangement: each tile's sums into its outputs at once, Q6_K's halves as tiles
    // Every limb a signed byte (l0, l1 and l2 less 128) for units of int8 by int8 alone; each row's sum of the block's
    // integers, Σq, puts back what the offset takes from the int32 sums (`wide_products`), so they are AMD's.
    let signed = units.signed;
    assert!(!signed || wide, "signed limbs in WIDE's arrangement alone");
    let cut = CUT.load(std::sync::atomic::Ordering::Relaxed); // timing only (`cut`)
    let per = threads / sh.pt; // threads a position takes while its limbs are made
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
    assert!(per * sh.pt == threads && vals.is_multiple_of(4) && (sh.rt * bw).is_multiple_of(threads) && sh.rt <= threads, "{sh:?} on {units:?}: {:?}", sh.fits(units));
    assert!(!made || ((sh.pt * 8).is_multiple_of(threads) && sh.pt <= threads && (threads / units.wave).is_multiple_of(4)), "{sh:?} on {units:?}: the limbs made ahead are copied by a whole number of chunks a thread, four planes of whole subgroups");
    // Bytes between rows of the weights (Q6_K's on WIDE units: its halves 32 bytes apart, 16 zeros after the first
    // and 16 before the second), between positions of a limb.
    let (ast, lst) = (if wide && halves { 64u32 } else { 32 }, 32u32);
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    if units.at_once && vulkan_model() {
        s.vulkan_memory();
    }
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
    let lb = if signed { i8t } else { u8t }; // the low limbs' bytes
    let limbs = [s.shared(lb, sh.pt * lst), s.shared(lb, sh.pt * lst), s.shared(lb, sh.pt * lst), s.shared(i8t, sh.pt * lst)];
    let dl = s.shared(f, sh.rt * if halves { 2 } else { 1 }); // the rows' scales of the block (Q6_K's: of its first 16 weights, then of its last)
    let el = s.shared(f, sh.pt);
    let ix = s.shared(i, 256);
    let nl = if tables { s.shared(i, 16) } else { 0 };
    let ml = if mins { s.shared(f, sh.rt) } else { 0 }; // the rows' -dmin m of the block
    let sl = if mins { s.shared(f, sh.pt) } else { 0 }; // the positions' sums of x over the block
    let sq = if signed { s.shared(i, sh.rt * if halves { 2 } else { 1 }) } else { 0 }; // the rows' Σq of the block (Q6_K's: of each half)
    let k = units.inner;
    let ma = s.mat_of(i8t, 16, k, op::USE_A);
    let mbu = if signed { 0 } else { s.mat_of(u8t, k, 16, op::USE_B) };
    let mbi = s.mat_of(i8t, k, 16, op::USE_B);
    let mc = s.mat(i, op::USE_ACC);
    let mbu = if signed { mbi } else { mbu }; // the low limbs' matrices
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
    let tot: Vec<Vec<u32>> = (0..tw).map(|_| (0..units.held).map(|_| s.local(f)).collect()).collect();
    let wn = sh.rt * bw / threads; // code words a thread
    let next_w: Vec<u32> = (0..wn).map(|_| s.local(u)).collect();
    let next_h: Vec<u32> = (0..wn).filter(|_| matches!(codes, Codes::Q5k | Codes::Q6k)).map(|_| s.local(u)).collect(); // Q5_K's fifth bits (Q6_K's high two) of the same weights
    let next_d: Vec<u32> = (0..sw).map(|_| s.local(u)).collect();
    let next_x: Vec<u32> = (0..if made { sh.pt * 8 / threads } else { vals / 4 }).map(|_| s.local(v4)).collect(); // with `made`, the thread's chunks of the limbs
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
        let index = |s: &mut Spv, e: u32| {
            let it = s.bitcast(i, e);
            let p_ix = s.at(op::WORKGROUP, i, ix, e);
            s.store(p_ix, it);
        };
        match threads {
            256 => index(s, tid),
            t if t > 256 => {
                let c256_ = s.cu(256);
                let few = s.ult(tid, c256_);
                s.when(few, |s| index(s, tid));
            }
            t => {
                for n in 0..256 / t {
                    let e = if n == 0 { tid } else {
                        let off = s.cu(t * n);
                        s.iadd(tid, off)
                    };
                    index(s, e);
                }
            }
        }
        if wide && halves {
            // Q6_K's rows of weights: the 16 zeros after a block's first half and before its second, written once.
            let zero8 = s.konst(op::CONSTANT, i8t, &[0]);
            let (c32, c64, total) = (s.cu(32), s.cu(64), s.cu(sh.rt * 32));
            for n in 0..(sh.rt * 32).div_ceil(threads) {
                let off = s.cu(threads * n);
                let e = s.iadd(tid, off);
                let inside = s.ult(e, total);
                s.when(inside, |s| {
                    let row = s.udiv(e, c32);
                    let byte = s.umod(e, c32);
                    let at = s.imul(row, c64);
                    let c16_ = s.cu(16);
                    let at = s.iadd(at, c16_);
                    let at = s.iadd(at, byte);
                    let pz = s.at(op::WORKGROUP, i8t, aq, at);
                    s.store(pz, zero8);
                });
            }
        }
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
        for j in 0..units.held {
            let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, j]);
            let vu = s.bitcast(u, v);
            rr.push(s.udiv(vu, c16));
            cc.push(s.umod(vu, c16));
        }
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[mc]);
        let held = s.cu(units.held);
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
            // With four subgroups, each its own plane; with more, subgroup g takes plane g % 4 with the others of its
            // plane, its threads (g / 4) wave on among them.
            let subgroups = threads / units.wave;
            let (plane, lane) = if subgroups == 4 {
                (wave, lane)
            } else {
                let c4 = s.cu(4);
                let plane = s.umod(wave, c4);
                let part = s.udiv(wave, c4);
                let cw = s.cu(units.wave);
                let at = s.imul(part, cw);
                (plane, s.iadd(at, lane))
            };
            let two = s.cu(2);
            let plane2 = s.imul(plane, two);
            for k in 0..sh.pt * 8 / threads {
                let ck = s.cu(threads / 4 * k);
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
                let off = s.cu(threads * n);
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
            if cut & CUT_LIMBS != 0 {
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
                let off = s.cu(threads * n);
                let wi = s.iadd(tid, off);
                let row = s.udiv(wi, bw_c);
                let kw = s.umod(wi, bw_c);
                let word = s.load(u, next_w[n as usize]);
                let dst = s.imul(row, ast_c);
                let mut qs: Vec<u32> = vec![]; // with `signed`, the word's weights' integers (i32)
                match codes {
                    Codes::Q8 => {
                        let wsigned = s.bitcast(i, word);
                        let c4 = s.cu(4);
                        let kw4 = s.imul(kw, c4);
                        let dst = s.iadd(dst, kw4);
                        for byte in 0..4u32 {
                            let (o, n8) = (s.cu(8 * byte), s.cu(8));
                            let q = s.op(op::BIT_FIELD_S_EXTRACT, i, &[wsigned, o, n8]);
                            if signed {
                                qs.push(q);
                            }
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
                        let dst = match wide {
                            // The block's second half 32 bytes on, past the zeros (`ast`).
                            true => {
                                let second = s.udiv(kw, c4);
                                let c32 = s.cu(32);
                                let skip = s.imul(second, c32);
                                s.iadd(dst, skip)
                            }
                            false => dst,
                        };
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
                            if signed {
                                qs.push(q);
                            }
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
                            if signed {
                                let qi = s.bitcast(i, q);
                                qs.push(qi);
                            }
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
                                if signed {
                                    qs.push(level);
                                }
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
                if signed {
                    // The row's Σq over the block (Q6_K: over each half), summed over the threads of its words, a cluster
                    // of the subgroup, and written by the first.
                    let mut part = qs[0];
                    for &q in &qs[1..] {
                        part = s.op(op::I_ADD, i, &[part, q]);
                    }
                    let cluster = if halves { 4 } else { bw };
                    let (scope, cl) = (s.cu(3), s.cu(cluster));
                    let total = s.op(op::GROUP_NON_UNIFORM_I_ADD, i, &[scope, 3, part, cl]); // ClusteredReduce
                    let first = s.umod(kw, cl);
                    let lead = s.ieq(first, c0);
                    s.when(lead, |s| {
                        let at = match halves {
                            true => {
                                let c4 = s.cu(4);
                                let second = s.udiv(kw, c4);
                                let skip = s.imul(second, rt_c);
                                s.iadd(row, skip)
                            }
                            false => row,
                        };
                        let pq = s.at(op::WORKGROUP, i, sq, at);
                        s.store(pq, total);
                    });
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
                            let comp = if j == 3 || signed { i8t } else { u8t };
                            s.when(here, |s| {
                                for wd in 0..4u32 {
                                    let word = s.op(op::COMPOSITE_EXTRACT, u, &[words, wd]);
                                    for e in 0..4u32 {
                                        let byte = s.byte(word, 8 * e);
                                        let l = match signed {
                                            // l less 128 for the low limbs: the byte's top bit turned.
                                            true => {
                                                let c128 = s.cu(if j == 3 { 0 } else { 128 });
                                                let turned = s.iadd(byte, c128);
                                                s.op(op::S_CONVERT, i8t, &[turned])
                                            }
                                            false => s.op(op::U_CONVERT, comp, &[byte]),
                                        };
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
            } else if cut & CUT_LIMBS != 0 {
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
                        let (l, pl_) = match signed {
                            // l less 128: the byte's top bit turned.
                            true => {
                                let c128 = s.cu(128);
                                let turned = s.iadd(byte, c128);
                                let l = s.op(op::S_CONVERT, i8t, &[turned]);
                                (l, s.at(op::WORKGROUP, i8t, limbs[j as usize], d))
                            }
                            false => {
                                let l = s.op(op::U_CONVERT, u8t, &[byte]);
                                (l, s.at(op::WORKGROUP, u8t, limbs[j as usize], d))
                            }
                        };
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
            if cut & CUT_SYNC == 0 {
                s.barrier();
            }
            // The next block's words, asked for now and used after these products.
            let nb = s.iadd(b, c1);
            let nb = s.umin(nb, last_block);
            fetch(s, nb);
            if wide {
                wide_products(s, &Wide { units, sh, halves, mins, ast, lst, wrow, wpos, aq, limbs, dl, el, ml, sl, sq, ma, mbu, mbi, mc, zc, m256, rt_c, c0, c16, rr: &rr, cc: &cc, tot: &tot, cut });
            } else {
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
                            (0..units.held as usize)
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
                    (0..units.held as usize)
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
                        (0..units.held as usize)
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
                        (0..units.held as usize)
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
                    for c in 0..units.held as usize {
                        let mut after = s.load(f, tot[slot][c]);
                        if cut & CUT_EPILOGUE != 0 {
                            // Timing only: the int32 sums added as integers into the output's bits.
                            let mut bits = s.bitcast(i, after);
                            for sums in pairs[slot].iter() {
                                for &m in sums {
                                    let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, c as u32]);
                                    bits = s.op(op::I_ADD, i, &[bits, v]);
                                }
                            }
                            let after = s.bitcast(f, bits);
                            s.store(tot[slot][c], after);
                            continue;
                        }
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
            }
            if cut & CUT_SYNC == 0 {
                s.barrier();
            }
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
                for c in 0..units.held as usize {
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

/// What `wide_products` takes of `product_on`'s kernel.
struct Wide<'a> {
    units: Units,
    sh: Shape,
    halves: bool,
    mins: bool,
    ast: u32,
    lst: u32,
    wrow: u32,
    wpos: u32,
    aq: u32,
    limbs: [u32; 4],
    dl: u32,
    el: u32,
    ml: u32,
    sl: u32,
    sq: u32,
    ma: u32,
    mbu: u32,
    mbi: u32,
    mc: u32,
    zc: u32,
    m256: u32,
    rt_c: u32,
    c0: u32,
    c16: u32,
    rr: &'a [u32],
    cc: &'a [u32],
    tot: &'a [Vec<u32>],
    cut: u8,
}

/// A block's products in `WIDE`'s arrangement, in `product_on`'s kernel: each of the subgroup's tiles of weights (Q6_K's
/// halves each a tile of its own, the other half zero), then by tile of positions the four limbs, and for each tile of
/// weights the sums of limb 1 then limb 0 and of limb 3 then limb 2, at once added into the tile's outputs as AMD's
/// kernel adds them: t = fma(f32(2^8 s3 + s2), 2^16, f32(2^8 s1 + s0)), y = fma(d, t 2^-S, y) for each half, then
/// Q4_K's and Q5_K's fma(-dmin m, Σx, y). A product of an inner size of 32 takes a block at once; of 16
/// (`WIDE_ON_AMD`), in two steps.
fn wide_products(s: &mut Spv, w: &Wide) {
    let (i, f, i8t, u8t) = (s.i32t(), s.f32t(), s.i8t(), s.ty(op::TYPE_INT, &[8, 0]));
    let sh = w.sh;
    let (ast_c, lst_c) = (s.cu(w.ast), s.cu(w.lst));
    let (tr_c, tp_c) = (s.cu(sh.tr), s.cu(sh.tp));
    let k16 = s.cf(65536.0);
    let rowt0 = s.imul(w.wrow, tr_c);
    let r16s: Vec<u32> = (0..sh.tr)
        .map(|t| {
            let tc = s.cu(t);
            let rowt = s.iadd(rowt0, tc);
            s.imul(rowt, w.c16)
        })
        .collect();
    // A block's 32 weights in products of an inner size of 16 or 32: their steps.
    let steps = 32 / w.units.inner;
    // Each tile of weights, and of Q6_K's halves, by step.
    let a: Vec<Vec<Vec<u32>>> = r16s
        .iter()
        .map(|&r16| {
            let at = s.imul(r16, ast_c);
            let parts: &[u32] = if w.halves { &[0, 32] } else { &[0] };
            parts
                .iter()
                .map(|&o| {
                    (0..steps)
                        .map(|ks| {
                            let at = match o + 16 * ks {
                                0 => at,
                                off => {
                                    let co = s.cu(off);
                                    s.iadd(at, co)
                                }
                            };
                            let pa = s.at(op::WORKGROUP, i8t, w.aq, at);
                            s.mload(w.ma, pa, op::ROW_MAJOR, ast_c)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let post0 = s.imul(w.wpos, tp_c);
    for q in 0..sh.tp {
        let qc = s.cu(q);
        let post = s.iadd(post0, qc);
        let p16 = s.imul(post, w.c16);
        let at0 = s.imul(p16, lst_c);
        let b: Vec<Vec<u32>> = (0..4usize)
            .map(|j| {
                let (comp, mat) = if j == 3 || w.units.signed { (i8t, w.mbi) } else { (u8t, w.mbu) };
                (0..steps)
                    .map(|ks| {
                        let at = match ks {
                            0 => at0,
                            _ => {
                                let k0 = s.cu(16 * ks);
                                s.iadd(at0, k0)
                            }
                        };
                        let pb = s.at(op::WORKGROUP, comp, w.limbs[j], at);
                        s.mload(mat, pb, op::COLUMN_MAJOR, lst_c)
                    })
                    .collect()
            })
            .collect();
        // The tile's positions' 2^-S, and Σx, for each component a thread holds.
        let column = |s: &mut Spv, table: u32| -> Vec<u32> {
            (0..w.units.held as usize)
                .map(|c| {
                    let at = s.iadd(p16, w.cc[c]);
                    let p = s.at(op::WORKGROUP, f, table, at);
                    s.load(f, p)
                })
                .collect()
        };
        let epilogue = w.cut & CUT_EPILOGUE == 0;
        let ev = if epilogue { column(s, w.el) } else { vec![] };
        let sv = if w.mins && epilogue { column(s, w.sl) } else { vec![] };
        for (t, &r16) in r16s.iter().enumerate() {
            let slot = t * sh.tp as usize + q as usize;
            let sums: Vec<[u32; 2]> = a[t]
                .iter()
                .map(|at| {
                    [(1usize, 0usize), (3, 2)].map(|(hi, lo)| {
                        let flags_hi = if hi == 3 || w.units.signed { op::ALL_SIGNED } else { 0xd };
                        let flags_lo = if w.units.signed { op::ALL_SIGNED } else { 0xd };
                        let mut sum = w.zc;
                        for (ks, &a_ks) in at.iter().enumerate() {
                            sum = s.mma(w.mc, a_ks, b[hi][ks], sum, flags_hi);
                        }
                        sum = s.op(op::I_MUL, w.mc, &[sum, w.m256]);
                        for (ks, &a_ks) in at.iter().enumerate() {
                            sum = s.mma(w.mc, a_ks, b[lo][ks], sum, flags_lo);
                        }
                        sum
                    })
                })
                .collect();
            for c in 0..w.units.held as usize {
                let mut after = s.load(f, w.tot[slot][c]);
                if !epilogue {
                    // Timing only: the int32 sums added as integers into the output's bits.
                    let mut bits = s.bitcast(i, after);
                    for pair in &sums {
                        for &m in pair {
                            let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, c as u32]);
                            bits = s.op(op::I_ADD, i, &[bits, v]);
                        }
                    }
                    let after = s.bitcast(f, bits);
                    s.store(w.tot[slot][c], after);
                    continue;
                }
                for (set, pair) in sums.iter().enumerate() {
                    let r = s.iadd(r16, if set == 0 { w.c0 } else { w.rt_c });
                    let at = s.iadd(r, w.rr[c]);
                    let mut low = s.op(op::COMPOSITE_EXTRACT, i, &[pair[0], c as u32]);
                    let mut high = s.op(op::COMPOSITE_EXTRACT, i, &[pair[1], c as u32]);
                    if w.units.signed {
                        // What the low limbs' offset of 128 took: (2^8 128 + 128) Σq from 2^8 s1 + s0, 128 Σq from 2^8 s3 + s2.
                        let pq = s.at(op::WORKGROUP, i, w.sq, at);
                        let sum_q = s.load(i, pq);
                        let (k32896, k128) = (s.ci(32896), s.ci(128));
                        let back_low = s.op(op::I_MUL, i, &[sum_q, k32896]);
                        let back_high = s.op(op::I_MUL, i, &[sum_q, k128]);
                        low = s.op(op::I_ADD, i, &[low, back_low]);
                        high = s.op(op::I_ADD, i, &[high, back_high]);
                    }
                    let low = s.op(op::CONVERT_S_TO_F, f, &[low]);
                    let high = s.op(op::CONVERT_S_TO_F, f, &[high]);
                    let t3 = s.fma(high, k16, low);
                    let scaled = s.fmul(t3, ev[c]);
                    let pd = s.at(op::WORKGROUP, f, w.dl, at);
                    let d = s.load(f, pd);
                    after = s.fma(d, scaled, after);
                }
                if w.mins {
                    let at = s.iadd(r16, w.rr[c]);
                    let pm = s.at(op::WORKGROUP, f, w.ml, at);
                    let m = s.load(f, pm);
                    after = s.fma(m, sv[c], after);
                }
                s.store(w.tot[slot][c], after);
            }
        }
    }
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

/// kbench's measure of whether the vector unit's other work adds to the matrix units' time (`kbench mma mix`): `rate`'s int8
/// products, `chains` of them a round, with `extra` other instructions of kind `kind` for each product (0: an f32 fused
/// multiply-add, 1: a shift and add of u32, 2: a conversion of an int32 to f32, 3: an f32 multiply), each on a variable of
/// its own that no product reads. `mode` 0: every subgroup runs both, in turn; 1: the workgroups of even number run the
/// products alone and the odd ones the other instructions alone, so that a SIMD holds subgroups of both kinds; 2: the
/// other instructions alone, in every workgroup.
pub fn rate_mix(rounds: u32, chains: u32, extra: u32, kind: u32, mode: u32) -> Vec<u32> {
    let mut s = Spv::new([THREADS, 1, 1], &[op::FLOAT16, op::INT8, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, i8t) = (s.u32t(), s.i32t(), s.f32t(), s.i8t());
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let out = s.storage(0, u, 4);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let table = s.shared(i8t, 512);
    let (ma, mb, mc) = (s.mat(i8t, op::USE_A), s.mat(i8t, op::USE_B), s.mat(i, op::USE_ACC));
    let zero = s.ci(0);
    let zc = s.fill(mc, zero);
    let accs: Vec<u32> = (0..chains).map(|_| s.local(mc)).collect();
    let vty = if matches!(kind, 1 | 4 | 5) { u } else { f };
    let vals: Vec<u32> = (0..chains * extra).map(|_| s.local(vty)).collect();
    let (c0, c1, c16, c256) = (s.cu(0), s.cu(1), s.cu(16), s.cu(256));
    let v = s.konst(op::CONSTANT, i8t, &[1]);
    let p = s.at(op::WORKGROUP, i8t, table, tid);
    s.store(p, v);
    let t2 = s.iadd(tid, c256);
    let p = s.at(op::WORKGROUP, i8t, table, t2);
    s.store(p, v);
    s.barrier();
    let pa = s.at(op::WORKGROUP, i8t, table, c0);
    let a = s.mload(ma, pa, op::ROW_MAJOR, c16);
    let pb = s.at(op::WORKGROUP, i8t, table, c256);
    let b = s.mload(mb, pb, op::COLUMN_MAJOR, c16);
    for &c in &accs {
        s.store(c, zc);
    }
    for (k, &v) in vals.iter().enumerate() {
        let start = s.iadd(tid, c1);
        let ck = s.cu(k as u32 * 977);
        let start = s.iadd(start, ck);
        let start = if matches!(kind, 1 | 4 | 5) { start } else { s.op(op::CONVERT_U_TO_F, f, &[start]) };
        s.store(v, start);
    }
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let odd = s.op(op::BITWISE_AND, u, &[gx, c1]);
    let odd = s.ieq(odd, c1);
    let boolean = s.boolean();
    let yes = s.konst(op::CONSTANT_TRUE, boolean, &[]);
    let no = s.konst(op::CONSTANT_FALSE, boolean, &[]);
    let (products, others) = match mode {
        1 => {
            let even = s.op(op::LOGICAL_NOT, boolean, &[odd]);
            (even, odd)
        }
        2 => (no, yes),
        _ => (yes, yes),
    };
    let (k_mul, k_add, k_sh) = (s.cf(1.0001), s.cf(0.5), s.cu(1));
    let n = s.cu(rounds);
    s.range(c0, n, c1, |s, _| {
        for (ci, &c) in accs.iter().enumerate() {
            s.when(products, |s| {
                let before = s.load(mc, c);
                let after = s.mma(mc, a, b, before, op::ALL_SIGNED);
                s.store(c, after);
            });
            s.when(others, |s| {
                for k in 0..extra as usize {
                    let var = vals[ci * extra as usize + k];
                    let x = s.load(vty, var);
                    let y = match kind {
                        0 => s.fma(x, k_mul, k_add),
                        1 => {
                            let sh = s.op(op::SHIFT_LEFT_LOGICAL, u, &[x, k_sh]);
                            s.iadd(sh, tid)
                        }
                        2 => {
                            let xi = s.bitcast(i, x);
                            s.op(op::CONVERT_S_TO_F, f, &[xi])
                        }
                        4 => {
                            // A shift alone: x rotated by one, as two shifts and an or would be; here x << 1 | x >> 31.
                            let a = s.op(op::SHIFT_LEFT_LOGICAL, u, &[x, k_sh]);
                            let c31 = s.cu(31);
                            let b = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[x, c31]);
                            s.op(op::BITWISE_XOR, u, &[a, b])
                        }
                        5 => {
                            // An add alone.
                            s.iadd(x, tid)
                        }
                        _ => s.fmul(x, k_mul),
                    };
                    s.store(var, y);
                }
            });
        }
    });
    let mut total = c0;
    for &c in &accs {
        let m = s.load(mc, c);
        let e = s.op(op::COMPOSITE_EXTRACT, i, &[m, 0]);
        let e = s.bitcast(u, e);
        total = s.iadd(total, e);
    }
    for &v in &vals {
        let x = s.load(vty, v);
        let x = s.bitcast(u, x);
        total = s.iadd(total, x);
    }
    let po = s.at(op::STORAGE_BUFFER, u, out, tid);
    s.store(po, total);
    s.finish()
}

/// `rate_int8` with chains no compiler can take for one another: chain k multiplies A by a B of its own, every component
/// k + 1, from a region of workgroup memory of its own, so its every word is `rounds` x `inner` x (k + 1) and a thread's
/// sum over the chains `rounds` x `inner` x `chains` (`chains` + 1) / 2. In `rate_int8` every chain is the same product
/// from the same start, and a compiler may compute it once: an RTX 3090 measured 305.5 T multiply-adds a second there,
/// about twice what NVIDIA gives for that card (284 int8 TOPS, 142 T multiply-adds).
pub fn rate_int8_apart(rounds: u32, chains: u32, inner: u32) -> Vec<u32> {
    let mut s = Spv::new([256, 1, 1], &[op::INT8, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    s.vulkan_memory();
    let (u, i, i8t) = (s.u32t(), s.i32t(), s.i8t());
    let out = s.storage(0, u, 4);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let region = 16 * inner; // bytes of A, and of each chain's B: a multiple of 256
    let table = s.shared(i8t, region * (1 + chains)); // A, then each chain's B
    for e in (0..region * (1 + chains)).step_by(256) {
        let value = s.konst(op::CONSTANT, i8t, &[(e / region).max(1)]);
        let from = s.cu(e);
        let at = s.iadd(tid, from);
        let p = s.at(op::WORKGROUP, i8t, table, at);
        s.store(p, value);
    }
    s.barrier();
    let (ma, mb, mc) = (s.mat_of(i8t, 16, inner, op::USE_A), s.mat_of(i8t, inner, 16, op::USE_B), s.mat_of(i, 16, 16, op::USE_ACC));
    let zero = s.ci(0);
    let zc = s.fill(mc, zero);
    let (c0, c1, stride) = (s.cu(0), s.cu(1), s.cu(inner));
    let pa = s.at(op::WORKGROUP, i8t, table, c0);
    let a = s.mload(ma, pa, op::ROW_MAJOR, stride);
    let bs: Vec<u32> = (0..chains)
        .map(|k| {
            let at = s.cu(region * (k + 1));
            let pb = s.at(op::WORKGROUP, i8t, table, at);
            s.mload(mb, pb, op::COLUMN_MAJOR, stride)
        })
        .collect();
    let accs: Vec<u32> = (0..chains).map(|_| s.local(mc)).collect();
    for &c in &accs {
        s.store(c, zc);
    }
    let n = s.cu(rounds);
    s.range(c0, n, c1, |s, _| {
        for (&c, &b) in accs.iter().zip(&bs) {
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

/// The regions of workgroup memory `rate_int8_whole` loads A and B from when they are fresh each round: region v of 16 x
/// `inner` int8 all (v % 4) + 1; in round r A is region r % FRESH and chain k's B region (r + k + 1) % FRESH.
pub const FRESH: u32 = 8;

/// `rate_int8` as a real kernel's loop has it, every product's work kept: chain k's B its own (every component k + 1,
/// region k + 1 of workgroup memory; A region 0, all 1), or with `fresh` A and B loaded anew each round from regions that
/// vary with the round (`FRESH`); then the chains' sums added and every component of the sum stored, subgroup s's 16 x
/// 16 int32 at word 256 s of `out`, row by row. In `rate_int8` and `rate_int8_apart` a thread keeps one component of
/// each chain, and a driver that computes a 16 x 16 product as two of 16 x 8 may leave out the half no one reads.
pub fn rate_int8_whole(rounds: u32, chains: u32, inner: u32, fresh: bool) -> Vec<u32> {
    let mut s = Spv::new([256, 1, 1], &[op::INT8, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    s.vulkan_memory();
    let (u, i, i8t) = (s.u32t(), s.i32t(), s.i8t());
    let out = s.storage(0, i, 4);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let region = 16 * inner; // bytes of A, and of each B: a multiple of 256
    let regions = if fresh { FRESH } else { 1 + chains };
    let table = s.shared(i8t, region * regions);
    for e in (0..region * regions).step_by(256) {
        let v = e / region;
        let value = s.konst(op::CONSTANT, i8t, &[if fresh { v % 4 + 1 } else if v == 0 { 1 } else { v }]);
        let from = s.cu(e);
        let at = s.iadd(tid, from);
        let p = s.at(op::WORKGROUP, i8t, table, at);
        s.store(p, value);
    }
    s.barrier();
    let (ma, mb, mc) = (s.mat_of(i8t, 16, inner, op::USE_A), s.mat_of(i8t, inner, 16, op::USE_B), s.mat_of(i, 16, 16, op::USE_ACC));
    let zero = s.ci(0);
    let zc = s.fill(mc, zero);
    let (c0, c1, stride, region_c) = (s.cu(0), s.cu(1), s.cu(inner), s.cu(region));
    let load = |s: &mut Spv, mat: u32, v: u32, layout: u32| {
        let at = s.imul(v, region_c);
        let p = s.at(op::WORKGROUP, i8t, table, at);
        s.mload(mat, p, layout, stride)
    };
    let held: Option<(u32, Vec<u32>)> = (!fresh).then(|| {
        let a = load(&mut s, ma, c0, op::ROW_MAJOR);
        let bs = (0..chains)
            .map(|k| {
                let v = s.cu(k + 1);
                load(&mut s, mb, v, op::COLUMN_MAJOR)
            })
            .collect();
        (a, bs)
    });
    let accs: Vec<u32> = (0..chains).map(|_| s.local(mc)).collect();
    for &c in &accs {
        s.store(c, zc);
    }
    let n = s.cu(rounds);
    s.range(c0, n, c1, |s, r| {
        let (a, bs) = match &held {
            Some((a, bs)) => (*a, bs.clone()),
            None => {
                let k8 = s.cu(FRESH);
                let va = s.umod(r, k8);
                let a = load(s, ma, va, op::ROW_MAJOR);
                let bs = (0..chains)
                    .map(|k| {
                        let ck = s.cu(k + 1);
                        let v = s.iadd(r, ck);
                        let v = s.umod(v, k8);
                        load(s, mb, v, op::COLUMN_MAJOR)
                    })
                    .collect();
                (a, bs)
            }
        };
        for (&c, &b) in accs.iter().zip(&bs) {
            let before = s.load(mc, c);
            let after = s.mma(mc, a, b, before, op::ALL_SIGNED);
            s.store(c, after);
        }
    });
    let mut total = s.load(mc, accs[0]);
    for &c in &accs[1..] {
        let m = s.load(mc, c);
        total = s.op(op::I_ADD, mc, &[total, m]);
    }
    let c256 = s.cu(256);
    let at = s.imul(wave, c256);
    let po = s.at(op::STORAGE_BUFFER, i, out, at);
    let c16 = s.cu(16);
    s.mstore(po, total, op::ROW_MAJOR, c16);
    s.finish()
}

/// kbench's measure of units that multiply int8 at an inner size of their own (`kbench mma wide`): `rate`'s
/// kernel with A of 16 x `inner`, B of `inner` x 16 and the int32 sums of 16 x 16, on a device of kbench's
/// own, in Vulkan's memory model. Every word it writes is `rounds` x `chains` x `inner`, as A and B are ones.
pub fn rate_int8(rounds: u32, chains: u32, inner: u32) -> Vec<u32> {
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

pub mod check;
pub mod floats;
pub mod placed;

#[cfg(test)]
mod tests;
