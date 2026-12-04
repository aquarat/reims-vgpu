//! A draw's own depth/stencil resident survives the out-of-memory reclaim its
//! colour-target admission runs.
//!
//! `execute_draw_inner` resolves the draw's resident depth/stencil attachment
//! first (the render pass is built from its load decision) and only then admits
//! the colour target through `registry_ensure`. When that admission ran out of
//! memory, the registry reclaim gave back every resident that was neither
//! pinned nor a sole copy. A depth resident is never a sole copy, so the reclaim
//! destroyed the draw's own depth image and view, and the draw went on to
//! attach the destroyed view.
//!
//! Driving that needs a real allocation failure, so this suite is ignored by
//! default and runs only where the operator gives the driver a small heap.
//! On Mesa's Asahi driver:
//!
//! ```text
//! HK_SYSMEM=$((512 << 20)) cargo test --test vk_draw_reclaim_in_use -- --ignored
//! ```
//!
//! Each step adds one more 1024x1024 depth/stencil resident (drawn into a
//! transient target), refreshes the depth resident `D`, and then runs the draw
//! under test: `D` loaded, into a fresh resident colour target. Sooner or later
//! that colour target is the allocation that fails and the reclaim runs inside
//! the draw. The suite stops at the first such draw and checks that `D` is still
//! resident with its content.
//!
//! **Serial:** one process-global engine.

#![cfg(feature = "backend-vulkan")]

use metal2vulkan::passes::Stage;
use reims_vgpu::backend::vulkan::engine::{
    self, DepthState, DrawRequest, PrimitiveTopology, SamplerCompareFunction, StencilFaceOps,
    StencilOp, StencilState, TargetIdentity,
};
use std::path::PathBuf;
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

fn translate_words(name: &str, stage: Stage) -> Vec<u32> {
    let tmp = std::env::temp_dir().join(format!(
        "draw_reclaim_in_use_{}_{}_{:?}",
        std::process::id(),
        name,
        stage
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("tmp");
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/air")
        .join(name);
    let spv = metal2vulkan::translate(path.to_str().unwrap(), stage, &tmp)
        .unwrap_or_else(|e| panic!("translate {name}: {e}"));
    let mut words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // As in the parity suite: the product widens the sampled bands once per
    // shader, and this helper calls the translator directly.
    reims_vgpu::runtime::spirv_bind::widen_sampled_bands(&mut words);
    words
}

const SIDE: u32 = 1024;

fn depth_identity(ref_: u32) -> TargetIdentity {
    TargetIdentity::Texture {
        ref_,
        width: SIDE,
        height: SIDE,
        generation: 0,
        stencil: true,
    }
}

fn depth_state(identity: TargetIdentity, load: bool) -> DepthState {
    let face = StencilFaceOps {
        compare: SamplerCompareFunction::Always,
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Replace,
        read_mask: 0xff,
        write_mask: 0xff,
    };
    DepthState {
        identity: Some(identity),
        test_enable: true,
        write_enable: true,
        compare: SamplerCompareFunction::Always,
        clear_value: 1.0,
        load,
        stencil: Some(StencilState {
            front: face,
            back: face,
            reference_front: 1,
            reference_back: 1,
            clear_value: 0,
            load,
        }),
    }
}

fn draw(
    vert: &[u32],
    frag: &[u32],
    depth: DepthState,
    target: Option<TargetIdentity>,
) -> DrawRequest {
    DrawRequest {
        vert_spirv: std::sync::Arc::new(vert.to_vec()),
        frag_spirv: std::sync::Arc::new(frag.to_vec()),
        width: SIDE,
        height: SIDE,
        vertex_count: 3,
        first_vertex: 0,
        instance_count: Some(1),
        base_instance: 0,
        primitive_topology: PrimitiveTopology(reims_vgpu_core::topology::PrimitiveType::Triangle),
        target_identity: target,
        skip_readback: true,
        depth: Some(depth),
        ..Default::default()
    }
}

/// How many colour-target registry reclaims the failure channel has recorded.
fn target_reclaims_logged() -> usize {
    std::fs::read_to_string(reims_vgpu_observe::fail_log_path())
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with("vram_reclaim_retry "))
        .count()
}

#[test]
#[ignore = "needs a small driver heap, e.g. HK_SYSMEM on Mesa's Asahi driver"]
fn a_reclaim_inside_a_draw_spares_its_depth_attachment() {
    reims_vgpu::observe::redirect_logs_for_tests();
    engine::test_reset_engine(engine_device());
    let vert = translate_words("render_tri.air", Stage::Vertex);
    let frag = translate_words("render_frag.air", Stage::Fragment);
    let d = depth_identity(1);

    for step in 0..2000u32 {
        // One more always-reclaimable depth resident towards the heap's limit.
        let filler = depth_identity(10_000 + step);
        if let Err(e) = engine::execute_draw_request(
            engine_device(),
            &draw(&vert, &frag, depth_state(filler, false), None),
        ) {
            eprintln!("step {step}: filler refused: {e}");
        }
        // Keep D resident with content (re-created if an earlier reclaim took it).
        if let Err(e) = engine::execute_draw_request(
            engine_device(),
            &draw(&vert, &frag, depth_state(d.clone(), false), None),
        ) {
            eprintln!("step {step}: refreshing D refused: {e}");
            continue;
        }
        if !engine::resident_content_ready(&d) {
            eprintln!("step {step}: D has no content after its refresh");
            continue;
        }

        // The draw under test: D loaded, into a fresh resident colour target.
        let target = TargetIdentity::Surface {
            id: 50_000 + step,
            width: SIDE,
            height: SIDE,
            generation: 1,
            format: reims_vgpu::backend::vulkan::translate::pixel::SCANOUT_FORMAT,
        };
        // Retire every submitted slot first, as a device between frames has: the
        // reclaim's victims are then destroyed at once rather than parked, its
        // retry can succeed, and the draw goes on to attach what it holds —
        // the shape the guest crash had.
        engine::test_quiesce_ring();
        let before = target_reclaims_logged();
        let result = engine::execute_draw_request(
            engine_device(),
            &draw(&vert, &frag, depth_state(d.clone(), true), Some(target)),
        );
        if target_reclaims_logged() == before {
            if let Err(e) = result {
                eprintln!("step {step}: draw refused without a target reclaim: {e}");
            }
            continue;
        }
        eprintln!(
            "step {step}: the target reclaim ran inside the draw; draw result: {:?}",
            result.as_ref().map(|_| "ok")
        );
        assert!(
            engine::resident_content_ready(&d),
            "the draw held D as its depth attachment, so the reclaim must have left it"
        );
        engine::test_quiesce_ring();
        return;
    }
    panic!("no step drove the reclaim inside the draw: is the driver heap small enough?");
}
