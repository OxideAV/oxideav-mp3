//! Run the separate corpus checks with `cargo test --test duration_comparison -- --ignored`.
//!
//! Check four tagged 44.1 kHz fixtures against their playback duration.

use std::fs;
use std::path::PathBuf;

use oxideav_core::Demuxer;
use oxideav_mp3::Mp3Demuxer;

fn fixture(name: &str) -> Mp3Demuxer {
    let p = PathBuf::from("../../docs/audio/mp3/fixtures")
        .join(name)
        .join("input.mp3");
    let f = fs::File::open(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    Mp3Demuxer::open(Box::new(f)).expect("open fixture")
}

#[test]
#[ignore = "requires the separate docs/audio/mp3/fixtures checkout"]
fn layer3_durations_track_ffprobe() {
    // ffprobe (FFmpeg) reports 0.800 s == 800_000 µs for each of
    // these four fixtures.
    let ffprobe_micros: i64 = 800_000;
    let names = [
        "layer3-cbr-320kbps-stereo-44100",
        "layer3-vbr-q5-stereo-44100",
        "layer3-with-id3v2-tag",
        "layer3-with-xing-vbri-tag",
    ];
    for name in names {
        let mp3 = fixture(name).duration_micros().expect("missing duration");
        let delta_micros = mp3 - ffprobe_micros;
        let delta_pct = (delta_micros as f64) / (ffprobe_micros as f64) * 100.0;
        eprintln!(
            "{name:<40}  oxideav={mp3} µs  ffprobe={ffprobe_micros} µs  Δ={delta_micros:+} µs ({delta_pct:+.2}%)"
        );
        // The 32 coded frames span ~836 ms including encoder delay
        // and padding. Allow up to 5% for a coded duration.
        assert!(
            delta_micros.abs() <= ffprobe_micros / 20,
            "{name} duration delta out of bound"
        );
    }
}
