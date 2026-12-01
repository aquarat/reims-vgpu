//! Requirements for multisampled framebuffer fetch, including primitive order.
//!
//! A subpass self-dependency only permits explicit barriers between draws. It
//! does not order attachment writes and input reads of overlapping primitives
//! within a draw. Fragment shader interlock orders shader memory accesses, not
//! the fixed-function colour writes that happen after the shader returns.

/// The advertised spelling through which colour ordering is enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorOrdering {
    #[default]
    Unsupported,
    Ext,
    Arm,
}

impl ColorOrdering {
    #[must_use]
    pub const fn extension(self) -> Option<&'static std::ffi::CStr> {
        match self {
            Self::Unsupported => None,
            Self::Ext => Some(ash::vk::EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_NAME),
            Self::Arm => Some(ash::vk::ARM_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_NAME),
        }
    }
}

/// Features selected for device enablement and per-sample framebuffer fetch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FetchSupport {
    pub sample_rate_shading: bool,
    pub color_ordering: ColorOrdering,
}

/// A per-sample fetch plan can only be constructed from both required features.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PerSampleFetch(());

impl PerSampleFetch {
    #[must_use]
    pub const fn subpass_flags(self) -> ash::vk::SubpassDescriptionFlags {
        ash::vk::SubpassDescriptionFlags::RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_EXT
    }

    #[must_use]
    pub const fn blend_flags(self) -> ash::vk::PipelineColorBlendStateCreateFlags {
        ash::vk::PipelineColorBlendStateCreateFlags::RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXT
    }
}

/// The missing part of a multisample resolve shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveGap {
    MultipleColorAttachments,
    SampleRateShading,
    RasterizationOrderColorAttachmentAccess,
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
        }
    }
}

impl FetchSupport {
    /// Resolve the plan from the same features used at device creation.
    pub const fn plan(self) -> Result<PerSampleFetch, ResolveGap> {
        if !self.sample_rate_shading {
            Err(ResolveGap::SampleRateShading)
        } else if matches!(self.color_ordering, ColorOrdering::Unsupported) {
            Err(ResolveGap::RasterizationOrderColorAttachmentAccess)
        } else {
            Ok(PerSampleFetch(()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_requires_both_features_and_carries_both_ordering_flags() {
        for color_ordering in [
            ColorOrdering::Unsupported,
            ColorOrdering::Ext,
            ColorOrdering::Arm,
        ] {
            assert_eq!(
                FetchSupport {
                    sample_rate_shading: false,
                    color_ordering
                }
                .plan(),
                Err(ResolveGap::SampleRateShading)
            );
            let plan = FetchSupport {
                sample_rate_shading: true,
                color_ordering,
            }
            .plan();
            if color_ordering == ColorOrdering::Unsupported {
                assert_eq!(
                    plan,
                    Err(ResolveGap::RasterizationOrderColorAttachmentAccess)
                );
            } else {
                let plan = plan.unwrap();
                assert!(!plan.subpass_flags().is_empty());
                assert!(!plan.blend_flags().is_empty());
            }
        }
    }
}
