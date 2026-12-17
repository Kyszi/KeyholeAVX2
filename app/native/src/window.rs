//! The app's window: WebView2 with the switches measured for the Edge window (app/host/window.mjs), the Edge window's
//! size, the page's title as its own, and every link that leads away from the host opened in the default browser. Its
//! close button asks the page first, which asks the person where an edit of a file is not saved (`asked`).
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::Duration;
use tauri::webview::{Color, NewWindowResponse};
use tauri::{AppHandle, Manager, PhysicalSize, Theme, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

/// The host's page, once the host has said where it is: the one place the window goes.
pub static HOST: OnceLock<Url> = OnceLock::new();

/// Whether the window may close at once: the page has let it (the host said `{"close": true}`), it did not answer in
/// time, or there is no host of this program's own to ask through (`--url`).
pub static RELEASED: AtomicBool = AtomicBool::new(false);
/// The close button's presses, and the last of them that the page answered by asking the person (`{"closing": "asking"}`):
/// while the person is asked, no fallback closes the window.
static ASKED: AtomicU64 = AtomicU64::new(0);
static HEARD: AtomicU64 = AtomicU64::new(0);
/// How long a close waits for the page's word before it closes all the same: a page that does not answer, or whose
/// host has ended, does not hold the window open.
const WAITS: Duration = Duration::from_secs(3);

/// WebView2's switches. wry's own (`--disable-features=...`) are given again, since these take their place; then the
/// two that keep the Edge window light (results/client.md, "What the app's window and host take"): drawing without the
/// GPU leaves its memory to the engine, and no built-in extension with a background page is started. WebView2 runs no
/// extension of the person's (Tauri leaves them off). The last two are the Edge window's `PAGE_FLAGS`
/// (app/host/window.mjs): no page fetched ahead for a `<link rel=prerender>`, and no WebRTC packet over UDP, which a page in
/// the preview could otherwise send past the content security policy that keeps it to its own server.
const SWITCHES: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection --disable-gpu --disable-extensions --disable-component-extensions-with-background-pages \
    --enable-features=NoStatePrefetchHoldback --webrtc-ip-handling-policy=disable_non_proxied_udp";

/// The window's outer size in logical pixels, the Edge window's (`--window-size=1240,860`), where the screen has room.
const SIZE: (f64, f64) = (1240.0, 860.0);
/// The smallest the window may be made, in logical pixels of its inside: the narrowest the page is drawn for
/// (app/tests/preview.mjs draws every screen at this size); below 444 pixels the top bar is wider than the window.
const LEAST: (f64, f64) = (480.0, 560.0);

/// Opens the window on `first` (a blank page, until the host says its address), its WebView2 data in `data`.
pub fn open(app: &AppHandle, first: Url, data: PathBuf) -> tauri::Result<WebviewWindow> {
    // Linux: the window opens on the blank page, and goes to `first` once its settings are made (`linux::tune`): a
    // change of the drawing's policy restarts the page's process, which would drop a load under way.
    #[cfg(target_os = "linux")]
    let (first, then) = (Url::parse("about:blank").unwrap(), first);
    let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(first))
        .title("Keyhole")
        .window_classname(crate::one::CLASS)
        .inner_size(SIZE.0, SIZE.1)
        .min_inner_size(LEAST.0, LEAST.1)
        .visible(false)
        .data_directory(data)
        .additional_browser_args(SWITCHES)
        .disable_drag_drop_handler() // the page takes dropped pictures itself
        .zoom_hotkeys_enabled(cfg!(windows)) // Ctrl and + or -, and Ctrl and the wheel, as in Edge (Linux: `linux::zoom`)
        .on_navigation(|url| stays(url))
        .on_new_window(|url, _| {
            outside(&url);
            NewWindowResponse::Deny
        })
        .on_document_title_changed(|window, title| {
            let _ = window.set_title(if title.is_empty() || title == "about:blank" { "Keyhole" } else { &title });
        })
        .build()?;
    #[cfg(target_os = "linux")]
    {
        linux::tune(&window)?;
        if then.as_str() != "about:blank" {
            window.navigate(then)?;
        }
    }
    // The page's ground, light or dark as Windows is set, until the page draws its own.
    let ground = if window.theme()? == Theme::Light { Color(0xf6, 0xf6, 0xf7, 0xff) } else { Color(0x18, 0x19, 0x1e, 0xff) }; // --bg of app/web/styles/tokens.css
    window.set_background_color(Some(ground))?;
    let asking = window.clone();
    window.on_window_event(move |event| {
        if let WindowEvent::CloseRequested { api, .. } = event {
            if asked(&asking) {
                api.prevent_close();
            }
        }
    });
    fit(&window)?;
    window.show()?;
    window.set_focus()?;
    Ok(window)
}

/// The close button was pressed: unless the window may close at once, the page is asked (app/web/main.js,
/// `keyholeClosing`), and the window closes when the host says so (`release`), or after WAITS if the page has not
/// answered by then. Gives whether the close waits.
fn asked(window: &WebviewWindow) -> bool {
    if RELEASED.load(SeqCst) || HOST.get().is_none() {
        return false; // no page of the host's yet: nothing to ask
    }
    let press = ASKED.fetch_add(1, SeqCst) + 1;
    if window.eval("window.keyholeClosing && window.keyholeClosing()").is_err() {
        return false;
    }
    let window = window.clone();
    std::thread::spawn(move || {
        std::thread::sleep(WAITS);
        if HEARD.load(SeqCst) < press && !RELEASED.load(SeqCst) {
            RELEASED.store(true, SeqCst);
            let _ = window.close();
        }
    });
    true
}

/// The page let the window close (the host said `{"close": true}`): it closes now.
pub fn release(app: &AppHandle) {
    RELEASED.store(true, SeqCst);
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.close();
    }
}

/// The page is asking the person whether to close (the host said `{"closing": "asking"}`): the window waits for the
/// answer, however long it takes, and no fallback closes it meanwhile.
pub fn heard() {
    HEARD.store(ASKED.load(SeqCst), SeqCst);
}

/// Shows the host's page in the window; false if there is no window.
pub fn show(app: &AppHandle, address: Url) -> bool {
    let _ = HOST.set(address.clone());
    app.get_webview_window("main").is_some_and(|window| window.navigate(address).is_ok())
}

/// Whether the window may go to `url`: the host's page, the blank page it starts on, and a picture the page saves (a
/// data: or blob: address, which WebView2 downloads). Any other http or https address opens in the default browser.
fn stays(url: &Url) -> bool {
    if matches!(url.scheme(), "data" | "blob") || url.as_str() == "about:blank" || HOST.get().is_some_and(|host| host.origin() == url.origin()) {
        return true;
    }
    outside(url);
    false
}

/// An address away from the host, in the default browser: http and https only.
fn outside(url: &Url) {
    if matches!(url.scheme(), "http" | "https") {
        let _ = tauri_plugin_opener::open_url(url.as_str(), None::<&str>);
    }
}

/// Gives the window the Edge window's outer size, no larger than the screen's work area, in the screen's middle.
fn fit(window: &WebviewWindow) -> tauri::Result<()> {
    let scale = window.scale_factor()?;
    let (outer, inner) = (window.outer_size()?, window.inner_size()?);
    let frame = (outer.width.saturating_sub(inner.width), outer.height.saturating_sub(inner.height));
    let mut size = ((SIZE.0 * scale) as u32, (SIZE.1 * scale) as u32);
    if let Some(screen) = window.current_monitor()? {
        let room = screen.work_area().size;
        size = (size.0.min(room.width), size.1.min(room.height));
    }
    window.set_size(PhysicalSize::new(size.0.saturating_sub(frame.0), size.1.saturating_sub(frame.1)))?;
    // Linux: a window not yet shown has no frame and its size not yet taken, so GTK's own centring misses; it is put
    // in the work area's middle by that size instead (the frame is the window manager's, a few pixels either way).
    #[cfg(target_os = "linux")]
    if let Some(screen) = window.current_monitor()? {
        let (at, room) = (screen.work_area().position, screen.work_area().size);
        let x = at.x + (room.width.saturating_sub(size.0) / 2) as i32;
        let y = at.y + (room.height.saturating_sub(size.1) / 2) as i32;
        return window.set_position(tauri::PhysicalPosition::new(x, y));
    }
    window.center()
}

/// WebKitGTK's counterparts of WebView2's switches, and the zoom WebView2 has built in.
#[cfg(target_os = "linux")]
mod linux {
    use gtk::gdk::{EventMask, ModifierType, ScrollDirection};
    use gtk::prelude::*;
    use tauri::WebviewWindow;
    use webkit2gtk::{HardwareAccelerationPolicy, SettingsExt, WebViewExt};

    /// Edge's steps of zoom, as Ctrl and + or - go through them.
    const STEPS: [f64; 17] = [0.25, 0.33, 0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0];

    /// The switches' counterparts: drawing without the GPU (`--disable-gpu`: its memory left to the engine), no WebRTC
    /// (WebKitGTK's default; WebView2's `disable_non_proxied_udp` keeps a page in the preview from sending past its
    /// content security policy), no names looked up ahead. WebKitGTK runs no extensions and fetches no page ahead for a
    /// `<link rel=prerender>`. Then Ctrl and + or - or 0, and Ctrl and the wheel, zoom the page as in Edge.
    pub fn tune(window: &WebviewWindow) -> tauri::Result<()> {
        window.with_webview(|webview| {
            let view = webview.inner();
            if let Some(settings) = WebViewExt::settings(&view) {
                settings.set_hardware_acceleration_policy(HardwareAccelerationPolicy::Never);
                settings.set_enable_webrtc(false);
                settings.set_enable_dns_prefetching(false);
            }
            view.add_events(EventMask::SCROLL_MASK | EventMask::SMOOTH_SCROLL_MASK);
            view.connect_key_press_event(|view, key| {
                if !key.state().contains(ModifierType::CONTROL_MASK) {
                    return gtk::glib::Propagation::Proceed;
                }
                let name = key.keyval().name().map(|n| n.to_string()).unwrap_or_default();
                let to = match name.as_str() {
                    "plus" | "equal" | "KP_Add" => step(view.zoom_level(), 1),
                    "minus" | "underscore" | "KP_Subtract" => step(view.zoom_level(), -1),
                    "0" | "KP_0" => 1.0,
                    _ => return gtk::glib::Propagation::Proceed,
                };
                view.set_zoom_level(to);
                gtk::glib::Propagation::Stop
            });
            view.connect_scroll_event(|view, scroll| {
                if !scroll.state().contains(ModifierType::CONTROL_MASK) {
                    return gtk::glib::Propagation::Proceed;
                }
                let way = match scroll.direction() {
                    ScrollDirection::Up => 1,
                    ScrollDirection::Down => -1,
                    ScrollDirection::Smooth => match scroll.delta().1 {
                        dy if dy < 0.0 => 1,
                        dy if dy > 0.0 => -1,
                        _ => 0,
                    },
                    _ => 0,
                };
                if way != 0 {
                    view.set_zoom_level(step(view.zoom_level(), way));
                }
                gtk::glib::Propagation::Stop
            });
        })
    }

    /// The next of Edge's steps from `now`, up (1) or down (-1).
    fn step(now: f64, way: i32) -> f64 {
        if way > 0 {
            STEPS.iter().copied().find(|s| *s > now + 0.001).unwrap_or(STEPS[STEPS.len() - 1])
        } else {
            STEPS.iter().rev().copied().find(|s| *s < now - 0.001).unwrap_or(STEPS[0])
        }
    }
}
