//! `LARP_D3D12_BACKGROUND` (launch, on by default since 21 Dec; `0` turns it
//! off): the D3D12 runtime's background work is switched off for the run. That
//! work is the driver compiling shaders again on the "D3D Background Thread"s,
//! for minutes after pipelines were made or loaded, beside the game. With `0`,
//! nothing is asked of the device and the runtime does as it always did.
//!
//! The call (`ID3D12Device6::SetBackgroundProcessingMode`) needs Windows'
//! Developer Mode. Where it is refused the log says so once and the run goes
//! on as without the switch.
//!
//! Not known: what the second compile is worth. Shaders it would have made
//! better stay as they were first compiled, so card time is to be compared
//! beside the stutters.
//!
//! After dilih-stable fc49d612 (its `background.rs`, from dsvk/bandaid a0dd1ec,
//! after Darner's `DARNER_D3D12_BACKGROUND`; GPL-3.0). There the work is off
//! unless the variable is 1; here 1 switches it off.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, ID3D12Device,
    ID3D12Device6,
};
use windows::core::Interface;

/// Called once, when the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) {
    if !larp_core::switch::on_unless_off("LARP_D3D12_BACKGROUND") {
        return;
    }
    match switch_off(device) {
        Ok(()) => tracing::info!("the runtime's background shader work is switched off (LARP_D3D12_BACKGROUND)"),
        Err(e) => tracing::warn!(
            error = %e,
            "LARP_D3D12_BACKGROUND: the runtime's background shader work could not be switched off and goes on as \
             before; the call needs Windows Developer Mode (Settings > System > For developers)"
        ),
    }
}

/// Asks the runtime to do no background work; what it has measured so far is
/// kept.
fn switch_off(device: &ID3D12Device) -> windows::core::Result<()> {
    let device6 = device.cast::<ID3D12Device6>()?;
    // SAFETY: a setting of a live device, with no event to signal and no out value.
    unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, D3D12CreateDevice, ID3D12Fence};

    /// Says whether this PC's runtime takes the call. Taken or refused, the
    /// device goes on working.
    #[test]
    #[ignore = "requires a D3D12 device; run by name with --nocapture"]
    fn the_device_takes_or_refuses_the_call_and_goes_on() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.expect("device");
        println!("SetBackgroundProcessingMode: {:?}", switch_off(&device));
        // SAFETY: live device.
        unsafe {
            device.GetDeviceRemovedReason().expect("the device was removed");
            let _fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
        }
    }
}
