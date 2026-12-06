//! A compute dispatch's own residents survive an out-of-memory reclaim that
//! runs while the dispatch is being prepared.
//!
//! `execute_compute_inner` resolves each copy-on-sample source and admits each
//! storage binding in order, and records only afterwards. When a later storage
//! admission ran out of memory, the compute-storage reclaim destroyed every
//! unpinned resident, the ones this dispatch had already resolved among them,
//! and the dispatch went on to record `vkCmdCopyImage` from (and
//! `vkCmdCopyImageToBuffer` of) destroyed images.
//!
//! Driving that needs a real allocation failure, so this suite is ignored by
//! default and runs only where the operator gives the driver a small heap.
//! On Mesa's Asahi driver, set the heap below the copied-image budget.
//! Otherwise ordinary between-dispatch trimming can remove the clean sample
//! before the test constructs the request that is meant to hold it.
//!
//! ```text
//! HK_SYSMEM=$((96 << 20)) cargo test --test vk_compute_reclaim_in_use -- --ignored
//! ```
//!
//! It fills the heap with 4 MiB compute-storage residents, one per step, and
//! after each fill runs a dispatch that samples resident `R` (copy-on-sample)
//! and admits two fresh storage residents. Sooner or later one of those
//! admissions is the allocation that fails, and the reclaim runs inside that
//! dispatch. The suite stops at the first such dispatch and checks that `R`
//! is still resident and still red.
//!
//! **Serial:** one process-global engine.

#![cfg(feature = "backend-vulkan")]

use reims_vgpu::backend::vulkan::engine::{
    self, ComputeBufferResource, ComputeRequest, ComputeResidentSampleBind,
    ComputeSampledImageResource, ComputeSampledSource, ComputeStorageImageResource,
    ComputeStorageResidency, StorageImageFormat,
};
use reims_vgpu::model::ComputeStorageResidencyKey;
use std::process::Command;
use std::sync::OnceLock;

fn engine_device() -> &'static reims_vgpu::model::DeviceState {
    static DEVICE: OnceLock<reims_vgpu::model::DeviceState> = OnceLock::new();
    DEVICE.get_or_init(|| {
        reims_vgpu::model::DeviceState::new(
            reims_vgpu::model::DeviceId(1),
            reims_vgpu_protocol::gva::PAGE_SHIFT_X86,
        )
    })
}

fn glsl(source: &str, name: &str) -> Vec<u32> {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("reclaim_in_use_{name}_{}.comp", std::process::id()));
    let spv = dir.join(format!("reclaim_in_use_{name}_{}.spv", std::process::id()));
    std::fs::write(&src, source).expect("write shader source");
    let status = Command::new("glslc")
        .args(["--target-env=vulkan1.2", "-o"])
        .arg(&spv)
        .arg(&src)
        .status()
        .expect("glslc is needed for this suite");
    assert!(status.success(), "glslc failed on {name}");
    std::fs::read(&spv)
        .expect("read SPIR-V")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const FILL: &str = r#"#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, rgba8) uniform writeonly image2D img;
void main() {
    imageStore(img, ivec2(gl_GlobalInvocationID.xy), vec4(1.0, 0.0, 0.0, 1.0));
}
"#;

const FETCH: &str = r#"#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 32) uniform texture2D tex;
layout(set = 0, binding = 0) buffer Out { vec4 texel; };
void main() {
    texel = texelFetch(tex, ivec2(0, 0), 0);
}
"#;

const R_SIDE: u32 = 4;
const BIG_SIDE: u32 = 1024;

fn key(mapping_id: u32, side: u32) -> ComputeStorageResidencyKey {
    ComputeStorageResidencyKey {
        mapping_id,
        map_generation: 1,
        surface_offset: 0,
        surface_bpr: side * 4,
        span_end: (side * side * 4) as u64,
        width: side,
        height: side,
        pixel_format: 0x46,
        texture_ref: 0,
    }
}

fn storage(
    binding: u32,
    identity: ComputeStorageResidencyKey,
    seed_generation: u32,
) -> ComputeStorageImageResource {
    ComputeStorageImageResource {
        destination: Default::default(),
        binding,
        array_element: 0,
        descriptor_count: 1,
        format: StorageImageFormat::Rgba8Unorm,
        width: identity.width,
        height: identity.height,
        bytes: vec![0u8; (identity.width * identity.height * 4) as usize],
        residency: Some(ComputeStorageResidency {
            identity,
            seed_generation,
            output_generation: seed_generation + 1,
        }),
        seed_skipped: false,
    }
}

fn fill(spirv: &[u32], identity: ComputeStorageResidencyKey, gen: u32) -> ComputeRequest {
    ComputeRequest {
        spirv: spirv.to_vec(),
        entry: "main".into(),
        dispatch: engine::ComputeDispatch::Workgroups([identity.width, identity.height, 1]),
        storage_buffers: vec![],
        sampled_images: vec![],
        samplers: vec![],
        storage_images: vec![storage(0, identity, gen)],
    }
}

fn sample_r(r: ComputeStorageResidencyKey, generation: u32) -> ComputeSampledImageResource {
    ComputeSampledImageResource {
        mip_levels: 1,
        binding: 32,
        array_element: 0,
        descriptor_count: 1,
        format: StorageImageFormat::Rgba8Unorm,
        width: r.width,
        height: r.height,
        source: ComputeSampledSource::ResidentCopy(ComputeResidentSampleBind {
            identity: r,
            generation,
        }),
    }
}

/// How many compute-storage reclaims the failure channel has recorded so far.
/// The test build writes it synchronously, so a count taken right after a
/// dispatch includes that dispatch's own line.
fn reclaims_logged() -> usize {
    std::fs::read_to_string(reims_vgpu_observe::fail_log_path())
        .unwrap_or_default()
        .matches("vram_compute_storage_reclaim_retry")
        .count()
}

#[test]
#[ignore = "needs a small driver heap, e.g. HK_SYSMEM on Mesa's Asahi driver"]
fn a_reclaim_inside_a_dispatch_spares_the_residents_it_holds() {
    reims_vgpu::observe::redirect_logs_for_tests();
    engine::test_reset_engine(engine_device());
    let fill_spv = glsl(FILL, "fill");
    let fetch_spv = glsl(FETCH, "fetch");
    let r = key(1, R_SIDE);
    // R's generation after its latest fill.
    let mut r_gen = 0u32;
    let mut next_mapping = 100u32;

    for step in 0..2000u32 {
        // Keep R resident and red. When an earlier reclaim took it, this
        // re-creates and re-seeds it; otherwise it is a generation-matched hit.
        // Each fill is followed by the runtime's own next step on its
        // synchronous rail: the bytes were read back and written to the guest,
        // so the resident is no longer the only copy and the reclaim may take
        // it. That is the state every resident was in when the guest crashed
        // the backend (`sole_copy=0` on the reclaim line).
        match engine::execute_compute_request(engine_device(), &fill(&fill_spv, r, r_gen)) {
            Ok(_) => {
                r_gen += 1;
                engine::note_resident_storage_copied_out(&r);
            }
            Err(e) => {
                eprintln!("step {step}: refilling R refused: {e}");
                continue;
            }
        }
        // One more 4 MiB resident towards the heap's limit.
        let filler = key(next_mapping, BIG_SIDE);
        next_mapping += 1;
        match engine::execute_compute_request(engine_device(), &fill(&fill_spv, filler, 0)) {
            Ok(_) => engine::note_resident_storage_copied_out(&filler),
            Err(e) => eprintln!("step {step}: filler refused: {e}"),
        }

        // The dispatch under test: R as a copy-on-sample source, then two
        // fresh storage residents admitted one after the other. The kernel
        // writes binding 0 only; the other two bindings are declared and
        // unused, which the layout allows, and are still resolved.
        let s0 = key(next_mapping, BIG_SIDE);
        let s1 = key(next_mapping + 1, BIG_SIDE);
        next_mapping += 2;
        let mut req = fill(&fill_spv, s0, 0);
        req.storage_images.push(storage(1, s1, 0));
        req.sampled_images.push(sample_r(r, r_gen));
        let before = reclaims_logged();
        let result = engine::execute_compute_request(engine_device(), &req);
        let reclaimed_inside = reclaims_logged() > before;
        if !reclaimed_inside {
            if let Err(e) = result {
                eprintln!("step {step}: dispatch refused without a compute reclaim: {e}");
            }
            continue;
        }
        eprintln!(
            "step {step}: the compute-storage reclaim ran inside the dispatch; \
             dispatch result: {:?}",
            result.as_ref().map(|_| "ok")
        );

        // R was held by that dispatch, so the reclaim must have left it.
        let fetch = ComputeRequest {
            spirv: fetch_spv.clone(),
            entry: "main".into(),
            dispatch: engine::ComputeDispatch::Workgroups([1, 1, 1]),
            storage_buffers: vec![ComputeBufferResource {
                binding: 0,
                bytes: vec![0; 16],
                writable: true,
            }],
            sampled_images: vec![sample_r(r, r_gen)],
            samplers: vec![],
            storage_images: vec![],
        };
        let out = engine::execute_compute_request(engine_device(), &fetch).expect(
            "R was held by the dispatch whose admission reclaimed, so it must still be resident",
        );
        let texel: Vec<f32> = out.buffers[0]
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(texel, vec![1.0, 0.0, 0.0, 1.0], "R must still read red");
        return;
    }
    panic!("no step drove the reclaim inside the dispatch: is the driver heap small enough?");
}
