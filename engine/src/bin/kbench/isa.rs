//! A kernel's machine code as the driver compiles it (`kbench isa NAME [CONSTANT=VALUE ...]`):
//! the WGSL through naga to SPIR-V as wgpu-hal writes it for the engine (bounds checks off, as
//! `Gpu::kernel` asks; workgroup memory zeroed by the driver), a compute pipeline on a device of
//! its own, and VK_AMD_shader_info's disassembly on stdout and the registers it uses on stderr.
//! The driver adds, multiplies and fuses as it sees fit (it reorders products and sums and makes
//! multiply-adds of them); a rewrite keeps a kernel's bits only by doing what its machine code
//! does, which this shows (results/qwen-kernels.md, the fourteenth pass).
use ash::vk;
use keyhole_engine::qwen4_kernels as k;
use std::collections::HashMap;

/// The kernels by name, or a file of WGSL; NAME:FORM an IQ4_NL kernel with its levels found
/// another way (rewrites::nl_form).
fn source(name: &str) -> String {
    if let Some((name, form)) = name.split_once(':') {
        return crate::rewrites::nl_form(&source(name), form);
    }
    // read_KQ@SHAPE: a read's experts by expert in a shape of kquant_reads (gate and up's rows of 2,048 for IQ4_XS,
    // down's of 512 for the K-quants), constants ROWS, BLOCKS and AT.
    if let Some((name, shape)) = name.strip_prefix("read_").and_then(|n| n.split_once('@')) {
        use keyhole_engine::kquants::Kq;
        let (kq, cols) = match name {
            "iq4xs" => (Kq::Iq4xs, 2048),
            "q4k" => (Kq::Q4k, 512),
            "q5k" => (Kq::Q5k, 2048),
            "q6k" => (Kq::Q6k, 512),
            _ => panic!("{name}: no K-quant's experts by expert of that name"),
        };
        return keyhole_engine::kquant_reads::by_expert(kq, cols, shape.parse().expect("a shape"));
    }
    // xmany_KQ@...: the experts by expert of engine/src/kquant_many.rs (its `parse`).
    if let Some(spec) = name.strip_prefix("xmany_") {
        return keyhole_engine::kquant_many::source_of(spec).expect("a kernel of kquant_many");
    }
    // short_KQ@COLS@SHAPE: a step's or a short run's product of rows of COLS in a shape of kquant_wide's `Dense`.
    if let Some(spec) = name.strip_prefix("short_") {
        let parts: Vec<&str> = spec.split('@').collect();
        let [kq, cols, shape] = parts[..] else { panic!("{name}: short_KQ@COLS@SHAPE") };
        return keyhole_engine::kquant_wide::product_for(keyhole_engine::kquant_reads::kind_named(kq).expect("a packing"), cols.parse().expect("a row's weights"), shape.parse().unwrap_or_else(|e| panic!("{e}")));
    }
    // up_KQ@LOW@SHAPE: a mixer's low-rank step, up product and output in one (kquant_wide::mixer_up_for); tile_q8@SHAPE,
    // tile_bf@SHAPE: a product in a `Tile`.
    if let Some(spec) = name.strip_prefix("up_") {
        let parts: Vec<&str> = spec.split('@').collect();
        let [kq, low, shape] = parts[..] else { panic!("{name}: up_KQ@LOW@SHAPE") };
        return keyhole_engine::kquant_wide::mixer_up_for(keyhole_engine::kquant_reads::kind_named(kq).expect("a packing"), low.parse().expect("a row's weights"), shape.parse().unwrap_or_else(|e| panic!("{e}")));
    }
    if let Some((kind, shape)) = name.strip_prefix("tile_").and_then(|n| n.split_once('@')) {
        let tile: k::Tile = shape.parse().unwrap_or_else(|e| panic!("{e}"));
        return if kind == "q8" { k::q8_as(tile) } else { k::bf16_as(tile) };
    }
    // many_KQ@RxT: a K-quant's experts by expert with R rows a half-workgroup and T pairs a column;
    // rows_KQ@T: kquant_rows's, a thread a row, T pairs a column.
    if let Some((name, shape)) = name.split_once('@') {
        use keyhole_engine::kquants::Kq;
        let kq = match name.trim_start_matches("many_").trim_start_matches("rows_") {
            "q4k" => Kq::Q4k,
            "q5k" => Kq::Q5k,
            "q6k" => Kq::Q6k,
            "iq4xs" => Kq::Iq4xs,
            _ => panic!("{name}: no K-quant's experts by expert of that name"),
        };
        if name.starts_with("rows_") {
            return keyhole_engine::kquant_rows::experts_rows_for(kq, 2048, shape.parse().expect("pairs"));
        }
        let (r, t) = shape.split_once('x').expect("a shape RxT");
        return keyhole_engine::kquant_kernels::experts_many_as(kq, r.parse().expect("rows"), t.parse().expect("pairs"), 64, 16);
    }
    match name {
        "delta" => k::delta(),
        "delta_runs" => k::delta_runs(),
        "delta_pieces" => k::delta_pieces(),
        "delta_chunks" => k::delta_chunks(),
        "delta_chunk_prep" => k::delta_chunk_prep(),
        "delta_chunk_walk" => k::delta_chunk_walk(),
        "delta_chunk_norm" => k::delta_chunk_norm(),
        "delta_runs_nowrite" => (0..128).fold(k::delta_runs(), |s, r| s.replace(&format!("            state[s1 + {r}u * DK] = c{r};\n"), "")),
        "conv" => k::conv(),
        "conv_long" => k::conv_long(),
        "conv_ring" => k::conv_ring(),
        "swiglu" => k::swiglu(),
        "after_moe" => k::after_moe(),
        "after_mixer" => k::after_mixer(),
        "after_moe_2048" => k::after_moe_at(2048).expect("written out at 2,048"),
        "after_mixer_2048" => k::after_mixer_at(2048).expect("written out at 2,048"),
        "pick" => k::pick(),
        "experts_in" => k::experts_in(),
        "experts_out" => k::experts_out(),
        "experts_in_plain" => k::experts_in_plain(),
        "experts_out_plain" => k::experts_out_plain(),
        "attend" => k::attend(),
        "attend_group" => k::attend_group(8, 2051),
        "idx_scores_long" => k::idx_scores_long(),
        "combine" => k::combine(),
        "after_moe_four" => k::after_moe_four(2048).expect("four at 2,048"),
        "after_mixer_four" => k::after_mixer_four(2048).expect("four at 2,048"),
        "attend_class" => k::attend_class(512, 16),
        "attend_join" => k::attend_join(),
        "attend_scores" => k::attend_scores(),
        "delta_relay" => k::delta_relay(4),
        "q8" => k::q8(1, 1),
        "q8_batch" => k::batch(k::q8(k::RB, k::TB), 12352, 2048), // the linear layers' input product of a piece, as qwen4.rs makes it
        "q8_batch_trade" => k::batch_form(k::q8(k::RB, k::TB), 12352, 2048, true), // with its halving by pairs of threads
        "q8_batch_up" => k::batch_form(k::q8(k::RB, k::TB), 8192, 256, false), // the mixers' up product of a piece, as it was
        "q8_batch_up_trade" => k::batch_form(k::q8(k::RB, k::TB), 8192, 256, true), // and as qwen4.rs makes it now
        "q8_pair" => k::q8(1, 2),
        "q8_quad" => k::q8(1, 4),
        // A long piece's experts by expert: IQ4_NL's (constants ROWS, BLOCKS, PERIOD, PART, MATRIX)
        // and of each K-quant (kquant_kernels::experts_many; ROWS, BLOCKS, AT).
        "many" => k::experts_many(),
        "many_q4k" => keyhole_engine::kquant_kernels::experts_many(keyhole_engine::kquants::Kq::Q4k),
        "many_q5k" => keyhole_engine::kquant_kernels::experts_many(keyhole_engine::kquants::Kq::Q5k),
        "many_q6k" => keyhole_engine::kquant_kernels::experts_many(keyhole_engine::kquants::Kq::Q6k),
        "many_iq4xs" => keyhole_engine::kquant_kernels::experts_many(keyhole_engine::kquants::Kq::Iq4xs),
        path =>std::fs::read_to_string(path).unwrap_or_else(|_| panic!("{path}: no kernel of that name and no such file")),
    }
}

pub fn isa(args: &[String]) {
    let src = source(args.first().map_or("delta", |s| s.as_str()));
    let constants: HashMap<String, f64> = args.iter().skip(1).filter_map(|a| a.split_once('=')).map(|(k, v)| (k.to_string(), v.parse().expect("a number"))).collect();
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("a valid module");
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).expect("the constants");
    use naga::proc::BoundsCheckPolicy::Unchecked;
    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        flags: naga::back::spv::WriterFlags::LABEL_VARYINGS | naga::back::spv::WriterFlags::FORCE_POINT_SIZE,
        bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked },
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native,
        ..Default::default()
    };
    let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).expect("SPIR-V");
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| {
            let kind = match var.space {
                naga::AddressSpace::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                naga::AddressSpace::Storage { .. } => vk::DescriptorType::STORAGE_BUFFER,
                _ => return None,
            };
            var.binding.as_ref().map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
        })
        .collect();
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        let physical = instance.enumerate_physical_devices().expect("devices").into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("a discrete GPU");
        let extensions = [ash::amd::shader_info::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let mut zeroed = vk::PhysicalDeviceVulkan13Features::default().shader_zero_initialize_workgroup_memory(true);
        let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut zeroed), None).expect("a device with VK_AMD_shader_info");
        let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("a shader module");
        let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("a set's layout")];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).expect("a pipeline's layout");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
        let amd = ash::amd::shader_info::Device::new(&instance, &device);
        let text = amd.get_shader_info_disassembly(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the disassembly");
        println!("{}", String::from_utf8_lossy(&text).trim_end_matches('\0'));
        let s = amd.get_shader_info_statistics(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the statistics");
        let r = s.resource_usage;
        eprintln!("{} VGPRs, {} SGPRs, {} bytes of workgroup memory, {} of scratch a thread", r.num_used_vgprs, r.num_used_sgprs, r.lds_usage_size_in_bytes, r.scratch_mem_usage_in_bytes);
    }
}

/// `kbench stats`: what the driver says of the kernels that write and read UD-IQ4_XS, as it compiled them
/// (VK_KHR_pipeline_executable_properties: registers, bytes of code, memory put aside, whatever it counts),
/// with their loops as written and written out (crate `unroll`).
pub fn stats() {
    use keyhole_engine::{kquant_kernels as kk, kquant_rows as kr, kquant_wide as kw, kquants::Kq};
    let wide = |s: &str| s.parse::<kw::Wide>().expect("a shape");
    let experts = vec![("COLS", 2048.0), ("FF", 512.0), ("GATE", 34816.0), ("EXPERT", 106496.0)];
    let dense = |rows: f64, blocks: f64| vec![("ROWS", rows), ("BLOCKS", blocks)];
    let all: Vec<(&str, String, Vec<(&str, f64)>)> = vec![
        ("gate and up, as built", kk::experts_in_together(Kq::Iq4xs), experts.clone()),
        ("gate and up, 0.1.14's", kk::together(&kk::experts_in_sized(Kq::Iq4xs, 2048, 512, true).0), experts.clone()),
        ("gate and up, 32x1", kw::experts_in(Kq::Iq4xs, 2048, wide("32x1"), true), experts.clone()),
        ("gate and up, 32x4", kw::experts_in(Kq::Iq4xs, 2048, wide("32x4"), true), experts.clone()),
        ("gate and up, 32x8", kw::experts_in(Kq::Iq4xs, 2048, wide("32x8"), true), experts.clone()),
        ("down, as built", kk::experts_out(Kq::Q4k), experts.clone()),
        ("down, 0.1.14's", kk::experts_out_sized(Kq::Q4k, 512, true).0, experts.clone()),
        ("down, 16x4", kw::experts_out(Kq::Q4k, 512, wide("16x4")), experts.clone()),
        ("Q8_0 product 1x1", k::q8(1, 1), dense(12352.0, 64.0)),
        ("Q8_0 product 1x4", k::q8(1, 4), dense(12352.0, 64.0)),
        ("Q8_0 product 1x8", k::q8(1, 8), dense(12352.0, 64.0)),
        ("Q8_0 product of a batch", k::batch(k::q8(k::RB, k::TB), 12352, 2048), [dense(12352.0, 64.0), vec![("PERIOD", 8.0)]].concat()),
        ("Q5_K product 1x1", kk::product(Kq::Q5k, 1, 1), dense(12288.0, 8.0)),
        ("Q5_K product 4x4", kk::product(Kq::Q5k, 4, 4), dense(12288.0, 8.0)),
        ("Q5_K product of a batch", kk::product_blocked(Kq::Q5k, 4, 8, 64, 16), dense(12288.0, 8.0)),
        ("by expert, gate, a thread a row", kr::experts_rows_for(Kq::Iq4xs, 2048, 16), [dense(512.0, 8.0), vec![("AT", 0.0)]].concat()),
        ("by expert, down, a thread a row", kr::experts_rows_for(Kq::Q4k, 512, 16), [dense(2048.0, 2.0), vec![("AT", 69632.0)]].concat()),
        ("by expert, gate, in columns", kk::experts_many(Kq::Iq4xs), [dense(512.0, 8.0), vec![("AT", 0.0)]].concat()),
    ];
    let teller = Teller::new().expect("a device with VK_KHR_pipeline_executable_properties");
    for (name, source, constants) in &all {
        for out in [false, true] {
            let written = keyhole_engine::unroll::unroll(source, constants);
            if out && written == *source {
                continue;
            }
            let (took, wave, said) = teller.told(if out { &written } else { source }, constants).unwrap_or_else(|e| panic!("{name}: {e}"));
            println!("{name}{}: compiled in {took:.0} ms, subgroups of {wave}; {}", if out { ", loops written out" } else { "" }, said.iter().map(|(what, n)| format!("{what} {n}")).collect::<Vec<_>>().join(", "));
        }
    }
}

/// A device of its own that compiles a kernel and says what the driver counts of it
/// (VK_KHR_pipeline_executable_properties). Never destroyed.
pub struct Teller {
    device: ash::Device,
    tell: ash::khr::pipeline_executable_properties::Device,
    _entry: ash::Entry,
}

impl Teller {
    /// None where the card's driver has no such extension.
    pub fn new() -> Option<Teller> {
        // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
        unsafe {
            let entry = ash::Entry::load().ok()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).ok()?;
            let physical = instance.enumerate_physical_devices().ok()?.into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)?;
            let name = ash::khr::pipeline_executable_properties::NAME;
            if !instance.enumerate_device_extension_properties(physical).ok()?.iter().any(|e| e.extension_name_as_c_str() == Ok(name)) {
                return None;
            }
            let extensions = [name.as_ptr()];
            let priorities = [1.0f32];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
            let mut zeroed = vk::PhysicalDeviceVulkan13Features::default().shader_zero_initialize_workgroup_memory(true);
            let mut told = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
            let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut zeroed).push_next(&mut told), None).ok()?;
            let tell = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
            Some(Teller { device, tell, _entry: entry })
        }
    }

    /// The milliseconds the kernel took to compile, its subgroups' threads, and what the driver counts, by name.
    pub fn told(&self, source: &str, constants: &[(&str, f64)]) -> Result<(f64, u32, Vec<(String, String)>), String> {
        use naga::proc::BoundsCheckPolicy::Unchecked;
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).map_err(|e| e.to_string())?;
        let constants: HashMap<String, f64> = constants.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).map_err(|e| e.to_string())?;
        let options = naga::back::spv::Options { lang_version: (1, 0), bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked }, zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native, ..Default::default() };
        let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
        let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).map_err(|e| e.to_string())?;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = module
            .global_variables
            .iter()
            .filter_map(|(_, var)| {
                let kind = match var.space {
                    naga::AddressSpace::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                    naga::AddressSpace::Storage { .. } => vk::DescriptorType::STORAGE_BUFFER,
                    _ => return None,
                };
                var.binding.as_ref().map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            })
            .collect();
        let failed = |e: vk::Result| e.to_string();
        // Safety: as in `new`; the pipeline is used here alone and destroyed after its last use.
        unsafe {
            let shader = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(failed)?;
            let sets = [self.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(failed)?];
            let layout = self.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).map_err(failed)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
            let began = std::time::Instant::now();
            let pipeline = self.device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)], None).map_err(|e| failed(e.1))?[0];
            let took = began.elapsed().as_secs_f64() * 1e3;
            let made = self.tell.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline)).unwrap_or_default();
            let text = |c: &[std::ffi::c_char]| std::ffi::CStr::from_ptr(c.as_ptr()).to_string_lossy().into_owned();
            let mut said = vec![];
            for i in 0..made.len() as u32 {
                for s in self.tell.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i)).unwrap_or_default() {
                    let value = match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{}", s.value.f64),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => format!("{}", s.value.i64),
                        _ => format!("{}", s.value.u64),
                    };
                    said.push((text(&s.name), value));
                }
            }
            self.device.destroy_pipeline(pipeline, None);
            Ok((took, made.first().map_or(0, |m| m.subgroup_size), said))
        }
    }

    /// The registers a thread of the kernel takes, where the driver counts them: NVIDIA's "Register Count", AMD's "numUsedVgprs".
    pub fn registers(&self, source: &str, constants: &[(&str, f64)]) -> Option<String> {
        let (_, _, said) = self.told(source, constants).ok()?;
        said.into_iter().find(|s| s.0 == "Register Count" || s.0 == "numUsedVgprs").map(|s| s.1)
    }
}

/// Every kernel of a folder that KEYHOLE_KERNELS_DIR filled (N.wgsl, and list.txt's lines "N K=V ... @ PLACE"):
/// a line each of its scratch a thread, its registers and its place, on one device (`kbench isascan DIR`).
pub fn scan(dir: &std::path::Path) {
    let list = std::fs::read_to_string(dir.join("list.txt")).expect("list.txt");
    use naga::proc::BoundsCheckPolicy::Unchecked;
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        let physical = instance.enumerate_physical_devices().expect("devices").into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("a discrete GPU");
        let extensions = [ash::amd::shader_info::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let mut zeroed = vk::PhysicalDeviceVulkan13Features::default().shader_zero_initialize_workgroup_memory(true);
        let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut zeroed), None).expect("a device with VK_AMD_shader_info");
        let amd = ash::amd::shader_info::Device::new(&instance, &device);
        for line in list.lines() {
            let (head, place) = line.split_once(" @ ").unwrap_or((line, ""));
            let mut parts = head.split_whitespace();
            let n = parts.next().expect("a number");
            let constants: HashMap<String, f64> = parts.filter_map(|a| a.split_once('=')).map(|(k, v)| (k.to_string(), v.parse().expect("a number"))).collect();
            let src = std::fs::read_to_string(dir.join(format!("{n}.wgsl"))).expect("a kernel");
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("a valid module");
            let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).expect("the constants");
            let options = naga::back::spv::Options {
                lang_version: (1, 0),
                flags: naga::back::spv::WriterFlags::LABEL_VARYINGS | naga::back::spv::WriterFlags::FORCE_POINT_SIZE,
                bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked },
                zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native,
                ..Default::default()
            };
            let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
            let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).expect("SPIR-V");
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = module
                .global_variables
                .iter()
                .filter_map(|(_, var)| {
                    let kind = match var.space {
                        naga::AddressSpace::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                        naga::AddressSpace::Storage { .. } => vk::DescriptorType::STORAGE_BUFFER,
                        _ => return None,
                    };
                    var.binding.as_ref().map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
                })
                .collect();
            let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("a shader module");
            let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("a set's layout")];
            let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).expect("a pipeline's layout");
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
            let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
            let r = amd.get_shader_info_statistics(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the statistics").resource_usage;
            let size = src.lines().find(|l| l.contains("@workgroup_size")).unwrap_or("").trim();
            println!("{n}\tscratch {}\tVGPRs {}\tLDS {}\t{place}\t{size}", r.scratch_mem_usage_in_bytes, r.num_used_vgprs, r.lds_usage_size_in_bytes);
            device.destroy_pipeline(pipeline, None);
        }
    }
}
