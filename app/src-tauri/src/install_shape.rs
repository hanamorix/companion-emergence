//! Detect how the current binary was installed on Linux.
//!
//! `appimage`  → running from an AppImage (APPIMAGE env var present)
//! `deb`       → /proc/self/exe under /usr/, /opt/
//! `native`    → macOS / Windows (no detection needed)
//! `unknown`   → Linux but exe path under /home/, /tmp/, etc.

use std::path::Path;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum InstallShape {
    AppImage,
    Deb,
    Native,
    Unknown,
}

impl InstallShape {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AppImage => "appimage",
            Self::Deb => "deb",
            Self::Native => "native",
            Self::Unknown => "unknown",
        }
    }
}

#[cfg(target_os = "linux")]
pub fn detect() -> InstallShape {
    let exe = std::fs::read_link("/proc/self/exe").ok();
    classify(std::env::var("APPIMAGE").is_ok(), exe.as_deref())
}

#[cfg(not(target_os = "linux"))]
pub fn detect() -> InstallShape {
    InstallShape::Native
}

/// An installed package wins over `APPIMAGE` (#924): that variable is inherited from any AppImage that started us.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn classify(appimage_set: bool, exe: Option<&Path>) -> InstallShape {
    match exe.map(classify_exe_path) {
        Some(InstallShape::Deb) => InstallShape::Deb,
        _ if appimage_set => InstallShape::AppImage,
        shape => shape.unwrap_or(InstallShape::Unknown),
    }
}

fn classify_exe_path(p: &Path) -> InstallShape {
    // First: with TMPDIR under /usr or /opt the AppImage's mount is there too.
    if nell_shortcut::has_temp_mount_component(p) {
        return InstallShape::AppImage;
    }
    let s = p.to_string_lossy();
    if s.starts_with("/usr/") || s.starts_with("/opt/") {
        return InstallShape::Deb;
    }
    InstallShape::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_usr_bin_is_deb() {
        assert_eq!(classify_exe_path(Path::new("/usr/bin/companion-emergence")), InstallShape::Deb);
    }

    #[test]
    fn classify_usr_lib_is_deb() {
        assert_eq!(classify_exe_path(Path::new("/usr/lib/companion-emergence/bin/app")), InstallShape::Deb);
    }

    #[test]
    fn classify_opt_is_deb() {
        assert_eq!(classify_exe_path(Path::new("/opt/companion-emergence/app")), InstallShape::Deb);
    }

    #[test]
    fn classify_appimage_mount_is_appimage() {
        assert_eq!(classify_exe_path(Path::new("/tmp/.mount_compXYZ/AppRun")), InstallShape::AppImage);
    }

    /// #924: every child of any AppImage inherits `APPIMAGE`, so it says nothing about an installed package.
    #[test]
    fn inherited_appimage_variable_does_not_turn_a_deb_into_an_appimage() {
        let deb = Some(Path::new("/usr/bin/companion-emergence"));
        assert_eq!(classify(true, deb), InstallShape::Deb);
        let mounted = Some(Path::new("/tmp/.mount_compXYZ/usr/bin/nellface"));
        assert_eq!(classify(true, mounted), InstallShape::AppImage);
        let extracted = Some(Path::new("/tmp/appimage_extracted_0123/usr/bin/nellface"));
        assert_eq!(classify(true, extracted), InstallShape::AppImage);
        // A TMPDIR under /opt or /usr puts the mount there; it is still an AppImage.
        let under_opt = Some(Path::new("/opt/tmp/.mount_compXYZ/usr/bin/nellface"));
        assert_eq!(classify(true, under_opt), InstallShape::AppImage);
        assert_eq!(classify(true, None), InstallShape::AppImage);
        assert_eq!(classify(false, None), InstallShape::Unknown);
    }

    #[test]
    fn classify_home_is_unknown() {
        assert_eq!(classify_exe_path(Path::new("/home/user/Downloads/Companion.AppImage")), InstallShape::Unknown);
    }
}
