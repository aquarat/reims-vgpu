//! Requirements for multisampled framebuffer fetch, including primitive order.
//!
//! A subpass self-dependency only permits explicit barriers between draws. It
//! does not order attachment writes and input reads of overlapping primitives
//! within a draw. Fragment shader interlock orders shader memory accesses, not
//! the fixed-function colour writes that happen after the shader returns.

/// Reported host features, for diagnosing the currently refused fetch path.
/// These are not enabled features and must not authorize pipeline creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FetchSupport {
    pub sample_rate_shading: bool,
    pub rasterization_order_color_attachment_access: bool,
}

/// The missing part of a multisample resolve shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveGap {
    MultipleColorAttachments,
    SampleRateShading,
    RasterizationOrderColorAttachmentAccess,
    /// Even a capable host still needs the per-sample shader variant, source
    /// image descriptors, and enabled pipeline/subpass ordering flags.
    PerSampleFetchLowering,
}

impl ResolveGap {
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::MultipleColorAttachments => "multiple_color_attachments",
            Self::SampleRateShading => "sample_rate_shading_unavailable",
            Self::RasterizationOrderColorAttachmentAccess => {
                "rasterization_order_color_attachment_access_unavailable"
            }
            Self::PerSampleFetchLowering => "per_sample_fetch_lowering_unimplemented",
        }
    }
}

impl FetchSupport {
    /// Explain why fetch remains refused, without mistaking reported features
    /// for an implemented and enabled execution path.
    #[must_use]
    pub const fn gap(self) -> ResolveGap {
        if !self.sample_rate_shading {
            ResolveGap::SampleRateShading
        } else if !self.rasterization_order_color_attachment_access {
            ResolveGap::RasterizationOrderColorAttachmentAccess
        } else {
            ResolveGap::PerSampleFetchLowering
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_names_the_missing_contract_without_enabling_an_unimplemented_path() {
        for (sample_rate_shading, rasterization_order_color_attachment_access, expected) in [
            (false, false, ResolveGap::SampleRateShading),
            (false, true, ResolveGap::SampleRateShading),
            (
                true,
                false,
                ResolveGap::RasterizationOrderColorAttachmentAccess,
            ),
            (true, true, ResolveGap::PerSampleFetchLowering),
        ] {
            assert_eq!(
                FetchSupport {
                    sample_rate_shading,
                    rasterization_order_color_attachment_access,
                }
                .gap(),
                expected
            );
        }
    }
}
