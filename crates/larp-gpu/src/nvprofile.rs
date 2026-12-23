//! The NVIDIA driver's shader heap setting for this program, written by
//! the program itself.
//!
//! NVIDIA's Windows driver keeps settings per application in profiles (its
//! driver settings database, by the program's file name) and applies a
//! process's profile to it. Setting [`SETTING`] is not in NVAPI's header;
//! its DWORD is treated as a requested virtual address space size in bytes.
//! The effective driver allocation is not verified by a profile readback. Until now
//! each user set it by hand with NVIDIA Profile Inspector (a profile, the
//! setting, the program added to it). Those steps are made here through
//! NVAPI's driver settings calls, before the host device is made:
//!
//! - The profile is the one the driver has for this program's path
//!   (`NvAPI_DRS_FindApplicationByName`): one a user made by hand is kept
//!   and used. With none, the program's file name is put into a profile of
//!   our own ([`PROFILE`]), made if it is not there, so a renamed program
//!   gets its own entry in the same profile.
//! - The default request is 1024 MiB. Missing and older 512 MiB
//!   values are upgraded; other nonzero values are retained unless an
//!   explicit 1024/2048 MiB override is supplied. The database is saved
//!   only if the profile or the requested value changes.
//! - The change is the user's driver configuration: it stays when the
//!   program is gone, and is undone by deleting the profile (Profile
//!   Inspector, or the driver's own settings program).
//!
//! - Writing the database needs administrator rights: NVAPI refuses
//!   `NvAPI_DRS_SetSetting` to a user without them with
//!   `NVAPI_INVALID_USER_PRIVILEGE` (-137, `nvapi_lite_common.h`), and the
//!   game is not started as administrator. So the steps are also the
//!   command `vodka.exe nvprofile` ([`command`]). If it exits with code 2,
//!   run it once as administrator. At each start the game checks the same
//!   setting ([`apply`]) and only writes it if needed.
//!
//! Not known: whether a write takes effect in the process that made it
//! (the driver may have read the profile already), so the line of a write
//! reports the persisted request, not the effective driver allocation. Nothing is done under Wine,
//! whose driver has no such database, nor where the driver is not NVIDIA's.

use std::ffi::c_void;

/// NVAPI's driver settings functions, by their numbers for
/// `nvapi_QueryInterface` (`nvapi_interface.h`).
const CREATE_SESSION: u32 = 0x0694_D52E;
const DESTROY_SESSION: u32 = 0xDAD9_CFF8;
const LOAD_SETTINGS: u32 = 0x375D_BD6B;
const SAVE_SETTINGS: u32 = 0xFCBC_7E14;
const CREATE_PROFILE: u32 = 0xCC17_6068;
const FIND_PROFILE_BY_NAME: u32 = 0x7E4A_9A0B;
const CREATE_APPLICATION: u32 = 0x4347_A9DE;
const FIND_APPLICATION_BY_NAME: u32 = 0xEEE5_66B2;
const SET_SETTING: u32 = 0x577D_D202;
const GET_SETTING: u32 = 0x73BF_8338;

const SETTING: u32 = 0x001A_BC0F;
const HEAP_1_GIB: u32 = 0x4000_0000;
const HEAP_2_GIB: u32 = 0x8000_0000;

fn parse_heap_mib(value: &str) -> Result<u32, String> {
    match value {
        "1024" => Ok(HEAP_1_GIB),
        "2048" => Ok(HEAP_2_GIB),
        _ => Err(format!("unsupported NVIDIA shader heap request {value:?}; use 1024 or 2048 MiB")),
    }
}

fn heap_request(before: u32, requested: Option<u32>) -> u32 {
    requested.unwrap_or(match before {
        0 | 0x2000_0000 => HEAP_1_GIB,
        current => current,
    })
}

fn profile_readback_ok(expected: u32, observed: u32) -> bool {
    observed == expected
}

#[test]
fn nomesh_profile_migrates_legacy_values_without_bitwise_or() {
    for old in [0, 0x2000_0000] {
        assert_eq!(heap_request(old, None), HEAP_1_GIB);
    }
    for existing in [HEAP_1_GIB, 0x6000_0000, HEAP_2_GIB, 0xc000_0000, 0x1234_0000] {
        assert_eq!(heap_request(existing, None), existing);
    }
    assert_eq!(heap_request(HEAP_2_GIB, Some(HEAP_1_GIB)), HEAP_1_GIB);
    assert_eq!(heap_request(HEAP_1_GIB, Some(HEAP_2_GIB)), HEAP_2_GIB);
    assert_eq!(parse_heap_mib("1024"), Ok(HEAP_1_GIB));
    assert_eq!(parse_heap_mib("2048"), Ok(HEAP_2_GIB));
    for invalid in ["", "0", "1536", "4096", "2GB"] {
        assert!(parse_heap_mib(invalid).is_err());
    }
}

#[test]
fn nomesh_profile_readback_requires_exact_value() {
    assert!(profile_readback_ok(HEAP_2_GIB, HEAP_2_GIB));
    assert!(profile_readback_ok(HEAP_1_GIB, HEAP_1_GIB));
    assert!(!profile_readback_ok(HEAP_2_GIB, HEAP_1_GIB));
    assert!(!profile_readback_ok(HEAP_2_GIB, 0xc000_0000));
    assert!(!profile_readback_ok(HEAP_1_GIB, 0xc000_0000));
    assert!(!profile_readback_ok(HEAP_2_GIB, 0));
}

/// The profile a program with none is put into.
const PROFILE: &str = "larp";

/// `NvAPI_Status` values with a meaning here.
const SETTING_NOT_FOUND: i32 = -160;
const PROFILE_NOT_FOUND: i32 = -163;
const EXECUTABLE_NOT_FOUND: i32 = -166;
const INVALID_USER_PRIVILEGE: i32 = -137;

/// `NvAPI_UnicodeString`.
type Text = [u16; 2048];

/// `NVDRS_PROFILE_V1`.
#[repr(C)]
struct Profile {
    version: u32,
    name: Text,
    gpu_support: u32,
    is_predefined: u32,
    applications: u32,
    settings: u32,
}

/// `NVDRS_APPLICATION_V1`.
#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    name: Text,
    friendly_name: Text,
    launcher: Text,
}

/// A value of `NVDRS_SETTING_V1`: a union whose largest member is the
/// binary one (a length and 4096 bytes), packed to 4; a DWORD is its first
/// four bytes.
#[repr(C)]
struct Value {
    dword: u32,
    rest: [u8; 4096],
}

/// `NVDRS_SETTING_V1` (packed to 4, which these fields are without it).
#[repr(C)]
struct Setting {
    version: u32,
    name: Text,
    id: u32,
    /// `NVDRS_SETTING_TYPE`: 0 is a DWORD.
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: Value,
    current: Value,
}

const _: () = assert!(
    size_of::<Profile>() == 4116 && size_of::<Application>() == 12296 && size_of::<Setting>() == 12320
);

type Handle = *mut c_void;

/// The functions, each with its signature from NVAPI's header.
struct Api {
    create_session: unsafe extern "C" fn(*mut Handle) -> i32,
    destroy_session: unsafe extern "C" fn(Handle) -> i32,
    load_settings: unsafe extern "C" fn(Handle) -> i32,
    save_settings: unsafe extern "C" fn(Handle) -> i32,
    create_profile: unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32,
    find_profile_by_name: unsafe extern "C" fn(Handle, *mut u16, *mut Handle) -> i32,
    create_application: unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32,
    find_application_by_name: unsafe extern "C" fn(Handle, *mut u16, *mut Handle, *mut Application) -> i32,
    set_setting: unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32,
    get_setting: unsafe extern "C" fn(Handle, Handle, u32, *mut Setting) -> i32,
}

/// A session of the settings database, ended when dropped.
struct Session<'a> {
    api: &'a Api,
    handle: Handle,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: the session this made.
        unsafe { (self.api.destroy_session)(self.handle) };
    }
}

/// What [`write`] found or did.
pub struct Done {
    /// The program was in no profile and was put into [`PROFILE`].
    pub added: bool,
    /// The setting's value in the profile before, and now.
    pub before: u32,
    pub now: u32,
}

/// Why [`write`] did not finish: the step, and NVAPI's status where a call
/// refused (0 otherwise).
struct Refused {
    why: String,
    status: i32,
}

impl From<String> for Refused {
    fn from(why: String) -> Self {
        Self { why, status: 0 }
    }
}

impl From<&str> for Refused {
    fn from(why: &str) -> Self {
        why.to_owned().into()
    }
}

/// `text` as NVAPI takes a string; `None` if it does not fit.
fn text(text: &str) -> Option<Box<Text>> {
    let units: Vec<u16> = text.encode_utf16().collect();
    let mut out: Box<Text> = Box::new([0; 2048]);
    // One unit at least stays the terminator.
    out.get_mut(..units.len()).filter(|_| units.len() < 2048)?.copy_from_slice(&units);
    Some(out)
}

/// A structure of NVAPI's, zeroed.
fn zeroed<T>() -> Box<T> {
    // SAFETY: called for the structures above, plain integers throughout.
    Box::new(unsafe { std::mem::zeroed() })
}

/// The functions; `Err` where NVAPI or its driver is not there.
fn load() -> Result<Api, String> {
    let query = crate::reflex::interface()?;
    let find = |id: u32, name: &str| {
        // SAFETY: NVAPI's one export, which takes a function's number and
        // returns the function or null.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let api = unsafe {
        Api {
            create_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Handle) -> i32>(find(
                CREATE_SESSION,
                "NvAPI_DRS_CreateSession",
            )?),
            destroy_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                DESTROY_SESSION,
                "NvAPI_DRS_DestroySession",
            )?),
            load_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                LOAD_SETTINGS,
                "NvAPI_DRS_LoadSettings",
            )?),
            save_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> i32>(find(
                SAVE_SETTINGS,
                "NvAPI_DRS_SaveSettings",
            )?),
            create_profile: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32,
            >(find(CREATE_PROFILE, "NvAPI_DRS_CreateProfile")?),
            find_profile_by_name: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut u16, *mut Handle) -> i32,
            >(find(FIND_PROFILE_BY_NAME, "NvAPI_DRS_FindProfileByName")?),
            create_application: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32,
            >(find(CREATE_APPLICATION, "NvAPI_DRS_CreateApplication")?),
            find_application_by_name: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, *mut u16, *mut Handle, *mut Application) -> i32,
            >(find(FIND_APPLICATION_BY_NAME, "NvAPI_DRS_FindApplicationByName")?),
            set_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32>(
                find(SET_SETTING, "NvAPI_DRS_SetSetting")?,
            ),
            get_setting: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(Handle, Handle, u32, *mut Setting) -> i32,
            >(find(GET_SETTING, "NvAPI_DRS_GetSetting")?),
        }
    };
    Ok(api)
}

/// `Ok` for status 0, else the call and its status.
fn ok(status: i32, call: &str) -> Result<(), Refused> {
    if status == 0 { Ok(()) } else { Err(Refused { why: format!("{call}: status {status}"), status }) }
}

/// Applies the requested setting through `api`.
fn write(api: &Api, requested: Option<u32>) -> Result<Done, Refused> {
    let path = std::env::current_exe().map_err(|e| format!("the program's path: {e}"))?;
    let file = path.file_name().and_then(|n| n.to_str()).ok_or("the program's file name is not text")?;
    let mut full = path.to_str().and_then(text).ok_or("the program's path does not fit an NVAPI string")?;
    let name = text(file).ok_or("the program's file name does not fit an NVAPI string")?;

    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: an out pointer for the session's handle.
    ok(unsafe { (api.create_session)(&mut handle) }, "NvAPI_DRS_CreateSession")?;
    let session = Session { api, handle };
    // SAFETY: the session.
    ok(unsafe { (api.load_settings)(session.handle) }, "NvAPI_DRS_LoadSettings")?;

    // The profile the driver has for this program, else ours with the
    // program put into it.
    let mut profile: Handle = std::ptr::null_mut();
    let mut application = zeroed::<Application>();
    application.version = crate::reflex::version::<Application>();
    // SAFETY: the session, a terminated string of NVAPI's length, and out
    // pointers for the profile and the application's record.
    let found =
        unsafe { (api.find_application_by_name)(session.handle, full.as_mut_ptr(), &mut profile, &mut *application) };
    let added = found == EXECUTABLE_NOT_FOUND;
    if added {
        let mut ours = text(PROFILE).expect("a short name");
        // SAFETY: the session, a terminated string and an out pointer.
        let status = unsafe { (api.find_profile_by_name)(session.handle, ours.as_mut_ptr(), &mut profile) };
        if status == PROFILE_NOT_FOUND {
            let mut made = zeroed::<Profile>();
            made.version = crate::reflex::version::<Profile>();
            made.name = *ours;
            // SAFETY: the session, the profile's description and an out pointer.
            ok(unsafe { (api.create_profile)(session.handle, &mut *made, &mut profile) }, "NvAPI_DRS_CreateProfile")?;
        } else {
            ok(status, "NvAPI_DRS_FindProfileByName")?;
        }
        let mut application = zeroed::<Application>();
        application.version = crate::reflex::version::<Application>();
        application.name = *name;
        // SAFETY: the session, the profile and the application's record.
        ok(
            unsafe { (api.create_application)(session.handle, profile, &mut *application) },
            "NvAPI_DRS_CreateApplication",
        )?;
    } else {
        ok(found, "NvAPI_DRS_FindApplicationByName")?;
    }

    let mut setting = zeroed::<Setting>();
    setting.version = crate::reflex::version::<Setting>();
    // SAFETY: the session, the profile and an out structure.
    let status = unsafe { (api.get_setting)(session.handle, profile, SETTING, &mut *setting) };
    let before = match status {
        0 if setting.kind == 0 => setting.current.dword,
        0 => return Err(format!("the setting is of type {}, not a DWORD", setting.kind).into()),
        SETTING_NOT_FOUND => 0,
        _ => return Err(Refused { why: format!("NvAPI_DRS_GetSetting: status {status}"), status }),
    };
    let now = heap_request(before, requested);
    if now != before {
        let mut setting = zeroed::<Setting>();
        setting.version = crate::reflex::version::<Setting>();
        setting.id = SETTING;
        setting.current.dword = now;
        // SAFETY: the session, the profile and the setting.
        ok(unsafe { (api.set_setting)(session.handle, profile, &mut *setting) }, "NvAPI_DRS_SetSetting")?;
    }
    if added || now != before {
        // SAFETY: the session.
        ok(unsafe { (api.save_settings)(session.handle) }, "NvAPI_DRS_SaveSettings")?;
    }
    let now = if added || now != before {
        drop(session);
        let mut handle: Handle = std::ptr::null_mut();
        ok(unsafe { (api.create_session)(&mut handle) }, "NvAPI_DRS_CreateSession (readback)")?;
        let session = Session { api, handle };
        ok(unsafe { (api.load_settings)(session.handle) }, "NvAPI_DRS_LoadSettings (readback)")?;
        let mut profile: Handle = std::ptr::null_mut();
        let mut application = zeroed::<Application>();
        application.version = crate::reflex::version::<Application>();
        ok(unsafe { (api.find_application_by_name)(session.handle, full.as_mut_ptr(), &mut profile, &mut *application) },
            "NvAPI_DRS_FindApplicationByName (readback)")?;
        let mut observed = zeroed::<Setting>();
        observed.version = crate::reflex::version::<Setting>();
        ok(unsafe { (api.get_setting)(session.handle, profile, SETTING, &mut *observed) }, "NvAPI_DRS_GetSetting (readback)")?;
        if observed.kind != 0 || !profile_readback_ok(now, observed.current.dword) {
            return Err(format!("NVIDIA profile readback mismatch: requested {now:#010x}, observed {:#010x} (type {})", observed.current.dword, observed.kind).into());
        }
        observed.current.dword
    } else {
        now
    };
    Ok(Done { added, before, now })
}

/// What [`ensure`] found or did.
pub enum Outcome {
    /// No NVAPI driver settings here (Wine, another card's driver): why.
    NotHere(String),
    /// The requested profile value was already present.
    Set(u32),
    /// The requested profile value was written.
    Written(Done),
    /// A step failed: why, and whether it was refused for want of
    /// administrator rights.
    Refused { why: String, needs_administrator: bool },
}

pub fn ensure() -> Outcome {
    ensure_with_request(None)
}

fn ensure_with_request(explicit_mib: Option<&str>) -> Outcome {
    // GPU unit tests can create a real host. Keep the test executable out
    // of the driver's settings database (hodenbaer #1496, 15fe5a33).
    if cfg!(test) {
        return Outcome::NotHere("driver profile changes disabled in GPU tests".to_owned());
    }
    if crate::host::on_wine() {
        return Outcome::NotHere("under Wine, whose driver has no settings database".to_owned());
    }
    let api = match load() {
        Ok(api) => api,
        Err(why) => return Outcome::NotHere(why),
    };
    let env = std::env::var("LARP_NV_SHADER_HEAP_MIB");
    let requested = match explicit_mib {
        Some(value) => parse_heap_mib(value).map(Some),
        None => match env {
            Ok(value) => parse_heap_mib(&value).map(Some),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(error.to_string()),
        },
    };
    let requested = match requested {
        Ok(value) => value,
        Err(why) => return Outcome::Refused { why, needs_administrator: false },
    };
    match write(&api, requested) {
        Ok(Done { added: false, before, now }) if before == now => Outcome::Set(now),
        Ok(done) => Outcome::Written(done),
        Err(Refused { why, status }) => Outcome::Refused { why, needs_administrator: status == INVALID_USER_PRIVILEGE },
    }
}

#[test]
fn gpu_tests_leave_the_driver_profile_alone() {
    assert!(matches!(ensure(), Outcome::NotHere(why) if why == "driver profile changes disabled in GPU tests"));
}

/// Before the host device is made: the setting is in this program's driver
/// profile from here on (the module's comment). What was found or done is
/// said in one line; a failure leaves the steps to the user.
pub(crate) fn apply() {
    let setting = format_args!("{SETTING:#010x}");
    match ensure() {
        Outcome::NotHere(why) => tracing::debug!(why, "NVIDIA driver profile: nothing set, no NVAPI driver settings here"),
        Outcome::Set(now) => {
            tracing::info!(%setting, value = format_args!("{now:#010x}"), "NVIDIA driver profile: the shader heap setting is set");
        }
        Outcome::Written(Done { added, before, now }) => tracing::info!(
            %setting,
            before = format_args!("{before:#010x}"),
            now = format_args!("{now:#010x}"),
            program_added_to_profile = added.then_some(PROFILE),
            "NVIDIA driver profile: the shader heap setting was written for this program; the driver may have read \
             the profile before this; effective heap size not verified"
        ),
        Outcome::Refused { why, needs_administrator: true } => tracing::warn!(
            %setting,
            why,
            "NVIDIA driver profile: the shader heap setting is not set, and writing it needs administrator rights: \
             run `vodka.exe nvprofile` as administrator once, or set \
             it by hand in this program's profile (NVIDIA Profile Inspector)"
        ),
        Outcome::Refused { why, needs_administrator: false } => tracing::warn!(
            %setting,
            why,
            "NVIDIA driver profile: the shader heap setting could not be written; set it by hand in this program's \
             profile (NVIDIA Profile Inspector)"
        ),
    }
}

/// `vodka.exe nvprofile`: [`ensure`], said in one line on standard output. The
/// exit code: 0 the setting is set (now or before), 1 a step failed, 2 the
/// write needs administrator rights, 3 nothing to do here (no NVIDIA
/// driver settings).
pub fn command(explicit_mib: Option<&str>) -> i32 {
    let path = std::env::current_exe().map_or_else(|_| "this program".to_owned(), |p| p.display().to_string());
    match ensure_with_request(explicit_mib) {
        Outcome::NotHere(why) => {
            println!("NVIDIA driver profile: nothing to set here ({why})");
            3
        }
        Outcome::Set(now) => {
            println!("NVIDIA driver profile: the shader heap setting is set for {path} ({SETTING:#010x} = {now:#010x})");
            0
        }
        Outcome::Written(Done { added, before, now }) => {
            let profile = if added { format!(" in profile \"{PROFILE}\", the program added to it") } else { String::new() };
            println!(
                "NVIDIA driver profile: the shader heap setting written for {path}{profile} ({SETTING:#010x}: \
                 {before:#010x} -> {now:#010x})"
            );
            0
        }
        Outcome::Refused { why, needs_administrator } => {
            if needs_administrator {
                println!("NVIDIA driver profile: writing the shader heap setting needs administrator rights ({why})");
                2
            } else {
                println!("NVIDIA driver profile: the shader heap setting could not be written ({why})");
                1
            }
        }
    }
}
