//! # oxideav-mp3
//!
//! **Status:** clean-room rebuild in progress (reset 2026-05-24).
//!
//! The prior implementation was retired under the workspace clean-room
//! policy: several of its data tables and decode-loop structures were
//! documented as having been consulted from external reference
//! implementations (their source, not the ISO/IEC specification),
//! which violates the clean-room provenance requirement regardless of
//! those references' licensing. The crate is being re-implemented from
//! scratch against ISO/IEC 11172-3:1993 and ISO/IEC 13818-3:1997
//! (numeric tables read only from those standards).
//!
//! ## What is implemented
//!
//! The [`frame`] module provides the MPEG audio **framing** layer:
//! the four-byte frame-header parser ([`frame::parse_header`] →
//! [`frame::Mp3FrameHeader`]), per-frame byte-length computation
//! including the padding slot, and a self-delimiting
//! [`frame::FrameWalker`] that iterates frames over a byte buffer with
//! mid-stream resynchronisation on bad sync.
//!
//! The [`side_info`] module parses the Layer III **side-information**
//! block for both layouts: MPEG-1 (ISO/IEC 11172-3 §2.4.1.7 /
//! §2.4.2.7) and MPEG-2 / MPEG-2.5 lower-sampling-frequency (ISO/IEC
//! 13818-3 §2.4.1.7 / §2.4.2.7). [`side_info::parse_side_info`] →
//! [`side_info::SideInfo`] dispatches on the header's
//! [`MpegVersion`], covering `main_data_begin`,
//! `private_bits`, MPEG-1 `scfsi`, and the full per-granule-per-channel
//! [`side_info::GranuleChannel`] record for both the long-block and
//! window-switching branches. The LSF form has one granule, an 8-bit
//! `main_data_begin`, a 9-bit `scalefac_compress`, and no `scfsi`.
//!
//! The [`scalefactors`] module implements the Layer III **scalefactor
//! decode** stage — the main-data step between side-information parsing
//! and Huffman decode. It models the main-data bit reservoir
//! ([`scalefactors::Reservoir`] / [`scalefactors::MainDataReader`]) and
//! reads the per-granule-per-channel scalefactors via
//! [`scalefactors::decode_scalefactors`] for both MPEG-1 (ISO/IEC
//! 11172-3 §2.4.2.7, with `slen1`/`slen2` from `scalefac_compress` and
//! `scfsi` reuse across granules) and MPEG-2 / MPEG-2.5 LSF (ISO/IEC
//! 13818-3 §2.4.3.4, deriving `slen1..slen4` + `nr_of_sfb` + `preflag`
//! + `intensity_scale` from the 9-bit `scalefac_compress`).
//!
//! The [`huffman`] module decodes the Layer III main-data
//! **Huffman** stage — the `huffmancodebits()` syntax of ISO/IEC
//! 11172-3:1993 §2.4.1.7 (`Huffmancodebits()` on p.18) with the
//! semantics of §2.4.2.7 (p.26–28). [`huffman::decode_huffman`]
//! produces the 576 quantized frequency lines `is[0..576]` of one
//! granule-channel from the three-region big-values partition
//! (region boundaries derived from `region0_count` / `region1_count`
//! and Table 3-B.8 long-block band-start indices, with codebook
//! selection per `table_select` over **all** Table 3-B.7 entries
//! 0..=31 — the small/medium tables 0..=13, the large 16×16 tables 15,
//! 16 and 24, and the linbits aliases 17..=23 (table 16 codes) and
//! 25..=31 (table 24 codes); tables 4 and 14 are "not used"), followed
//! by the count1 quadruple partition (table A or B per
//! `count1table_select`) decoded until the granule's part-3 bit
//! budget is exhausted; the remaining lines are zero-filled.
//!
//! The `requantize` module implements the Layer III
//! **requantization** stage — ISO/IEC 11172-3:1993 §2.4.3.4.7.1 — which
//! turns the 576 quantized integer lines `is[576]` of one
//! granule-channel into 576 float frequency lines `xr[576]`.
//! [`requantize::requantize`] applies the power-law `|is|^(4/3)`, the
//! `global_gain`/`subblock_gain` exponential, and the per-scalefactor-band
//! scalefactor (with the [`requantize::PRETAB`] preemphasis table from
//! Annex B.6 when `preflag` is set), covering the long-block formula,
//! the short-block per-window form with `subblock_gain`, the mixed-block
//! split (long bands 0..8 / lines 0..36, then short bands 3..12), and
//! the LSF variant (which shares the same §2.4.3.4 formula).
//!
//! The `reorder` module implements the Layer III **short-block
//! reordering** stage — ISO/IEC 11172-3:1993 §2.4.3.4.8 — which rewrites
//! the requantized short-block lines from their native
//! `(scf_band, window, freqline)` Huffman interleave into subband order
//! `xr[subband][window][freqline]`, so each consecutive run of 18 lines
//! forms one polyphase subband (6 frequency lines × 3 windows) for the
//! IMDCT. [`reorder::reorder`] reorders pure short blocks and the short
//! region of mixed blocks (short bands 3..12, lines 36..) while leaving
//! long blocks and the mixed-block long region (lines 0..36) unchanged.
//!
//! The [`stereo`] module implements the Layer III **stereo processing**
//! stage — ISO/IEC 11172-3:1993 §2.4.3.4.9 (with the ISO/IEC 13818-3:1997
//! §2.4.3.2 intensity modifications for MPEG-2 / MPEG-2.5 LSF) — which
//! reconstructs the left/right channels of a joint-stereo granule from the
//! transmitted mid/side and intensity-position representations.
//! [`stereo::process_stereo`] applies the MS matrix
//! (`L = (M+S)/√2`, `R = (M-S)/√2`) and/or intensity stereo (per-band
//! `is_pos` taken from the right channel's scalefactors) per the
//! `mode_extension` header bits, deriving the intensity bound from the
//! last non-zero right-channel line (per window for short blocks) and
//! covering the MPEG-1 `tan(is_pos·π/12)` formula plus the LSF power-law
//! `i0` factors selected by `intensity_scale`.
//!
//! The [`alias`] module implements the Layer III **alias reduction**
//! stage — ISO/IEC 11172-3:1993 §2.4.3.4.10.1 — the eight-butterfly
//! decorrelation across each subband boundary that precedes the IMDCT.
//! [`alias::alias_reduce`] applies the §2.4.3.4.10.1 pseudo code over the
//! 31 subband boundaries of a granule-channel's reordered `xr[576]`,
//! using the butterfly coefficients `cs[i] = 1/√(1+c[i]²)` and
//! `ca[i] = c[i]/√(1+c[i]²)` derived from the Table 3-B.9 raw
//! coefficients ([`alias::ALIAS_C`]); granules with `block_type == 2`
//! (short or mixed) pass through unchanged per the spec's literal
//! `block_type`-only test.
//!
//! The [`imdct`] module implements the Layer III **IMDCT, windowing,
//! overlap-add and frequency inversion** — ISO/IEC 11172-3:1993
//! §2.4.3.4.10.2 / §2.4.3.4.10.3 / §2.4.3.4.10.4 / §2.4.3.4.10.5 — the
//! per-subband transform stack that runs after alias reduction and
//! produces the 32×18 subband-domain time samples consumed by the
//! polyphase synthesis filterbank (a later stage). [`imdct::imdct_granule`]
//! runs the 36-point or three-12-point IMDCT, applies the
//! [`side_info::BlockType`]-specific window
//! (normal / start / short(3×) / stop, including a mixed block's two
//! lowest long subbands), overlap-adds the saved second half of the
//! previous granule via [`imdct::ImdctState`], saves the new second
//! half, and negates every odd time sample of every odd subband.
//!
//! The [`synth`] module implements the **polyphase synthesis subband
//! filterbank** — ISO/IEC 11172-3:1993 §2.4.3.2 / Figure A.2 — the last
//! decode stage. [`synth::synth_granule`] consumes one granule-channel's
//! 32×18 subband-time block (the output of [`imdct::imdct_granule`]) and
//! emits 576 PCM samples per granule per channel, running 18 sequential
//! [`synth::synth_row`] passes over the 1024-value [`synth::SynthState`]
//! shift register, the 64×32 matrixing
//! `N[i,k] = cos((16+i)·(2k+1)·π/64)`, the [`synth::D_TABLE`]
//! 512-coefficient window, and the 16-tap summation.
//!
//! The [`demuxer`] module wraps [`frame::FrameWalker`] in an
//! [`oxideav_core::Demuxer`] implementation. [`demuxer::Mp3Demuxer`]
//! opens an MP3 stream over a [`Read`] + [`Seek`] source, skips an
//! optional ID3v2 tag at the head (10-byte header + synchsafe-sized
//! body + optional v2.4 footer; layouts per `docs/container/id3/`)
//! and an optional ID3v1 trailer at the tail (128 bytes whose first
//! three are `TAG`; layout per `docs/audio/mp3/datavoyage-mpgscript-
//! mpeghdr.html` §"MPEG Audio Tag ID3v1"), detects a Xing / Info
//! VBR-info frame after the side-info bytes of the first MPEG audio
//! frame ([`demuxer::parse_xing_info`]), and emits one
//! [`oxideav_core::Packet`] per MPEG audio frame thereafter, with
//! per-packet PTS in the stream's `1/sample_rate` time base. Duration
//! and seeking use the Xing TOC when present (VBR percentile lookup)
//! and proportional byte-offset arithmetic otherwise (CBR
//! `bytes/(bitrate/8)`).
//!
//! The [`encoder`] module begins the **Layer III encoder** with its
//! Phase 1 bitstream-formatting half — the part that needs no
//! psychoacoustic model. [`encoder::write_header`] writes the four-byte
//! frame header (ISO/IEC 11172-3 §2.4.1.3 / §2.4.2.3), and
//! [`encoder::write_side_info`] writes the Layer III side-information
//! block (ISO/IEC 11172-3 §2.4.1.7 for MPEG-1, ISO/IEC 13818-3 §2.4.1.7
//! for MPEG-2 / MPEG-2.5 LSF); each is the exact byte-for-byte inverse of
//! the matching parser in [`frame`] / [`side_info`].
//! [`encoder::encode_silent_frame`] produces a complete, self-delimiting
//! all-zero-quantization Layer III frame (`part2_3_length == 0`,
//! `big_values == 0` for every granule-channel, no CRC, zero-filled main
//! data) sized to [`frame::Mp3FrameHeader::frame_len`] — a structurally
//! valid MP3 frame a conformant decoder reconstructs to silence.
//! [`encoder::make_silent_header`] is a CBR convenience constructor that
//! resolves a bitrate / sample-rate / channel-mode triple to the raw
//! header indices.
//!
//! ## What is not implemented yet
//!
//! No frame-driver / decoder API, and no *audio* encoder (the encoder so
//! far is framing-only — Phase 1). The PCM-producing decode pipeline
//! (Huffman → requantize → reorder → stereo → alias → IMDCT →
//! synthesis) is complete end-to-end at the granule level: feed an
//! [`huffman::decode_huffman`]-produced `[i32; 576]` through the stack
//! and out comes a `[f32; 576]` PCM run. The Huffman stage covers
//! **all** Table 3-B.7 codebooks (0..=31 minus the unused 4 and 14).
//! The encoder side has begun **Phase 2** with the `mdct` module:
//! the §2.4.3.4.10.2 forward MDCT primitive ([`mdct::mdct`]) for
//! 36-point (long-block) and 12-point (short sub-block) transforms,
//! the analysis-side §2.4.3.4.10.3 windowing
//! ([`mdct::window_long_family_analysis`] +
//! [`mdct::window_short_analysis`], with the [`mdct::analysis_long_window`]
//! / [`mdct::analysis_short_window`] primitives) for all four block
//! types, and the analysis-side §2.4.3.4.10.4 forward overlap split
//! ([`mdct::MdctState`] / [`mdct::forward_overlap`]). End-to-end Princen-
//! Bradley TDAC verified on the long-block path: a three-granule
//! forward-overlap → window → MDCT → IMDCT → window → overlap-add
//! recovers the interior granule scaled by `n/2 = 18` exactly.
//!
//! The [`analysis`] module adds the **polyphase analysis subband
//! filterbank** — ISO/IEC 11172-3:1993 Annex C §C.1.3 / Figure C.4 — the
//! first encoder stage that splits broadband PCM into 32 critically-
//! sampled subbands (the algebraic dual of the §2.4.3.2 / Figure A.2
//! synthesis filterbank in [`synth`]). [`analysis::analyze_row`] consumes
//! one 32-PCM-sample block and emits one 32-subband-sample row by
//! running the Figure C.4 sequence (input shift register update → 512-tap
//! window by the Annex C Table C.1 [`analysis::C_TABLE`] → 8-fold partial
//! calculation `Y[i] = Σ_j Z[i + 64j]` → 64×32 matrixing
//! `M[i,k] = cos((2i+1)(k-16)π/64)` via [`analysis::m_coefficient`]).
//! [`analysis::analyze_granule`] wraps 18 rows into one Layer III
//! granule-channel's 32×18 subband-time block, the exact analysis-side
//! mirror of [`synth::synth_granule`]. End-to-end QMF round-trip
//! verified: per-subband DC tones driven through [`synth::synth_row`] for
//! 32 rows and fed through [`analysis::analyze_row`] recover the
//! original subband-domain coefficient at every settled row (rows
//! 20..32) with RMS deviation below `1e-6` and cross-band leakage RMS
//! likewise below `1e-6`, for every subband independently.
//!
//! The `quantize` module adds the **encoder-side §2.4.3.4.7
//! quantization primitive** — the algebraic inverse of
//! [`requantize::requantize`]. Given a target `xr[576]` and an
//! already-chosen `GranuleChannel` + `ScaleFactors` configuration,
//! [`quantize::quantize`] computes the integer Huffman-input buffer
//! `is[576]` such that feeding `is` back through
//! [`requantize::requantize`] (same `gc` / `sf` / sample-rate / version)
//! reproduces `xr` within `f32` round-to-nearest precision. It is the
//! pure primitive — no `global_gain` search, no bit allocation, no
//! scalefactor estimation, no noise-shaping iteration — those are
//! subsequent steps.
//!
//! The [`inner_loop`] module adds the **inner-loop `global_gain`
//! search** — the rate-control loop of ISO/IEC 11172-3:1993 Annex C
//! §C.1.5.4.4 (informational) — that wraps the `quantize` primitive.
//! Holding a chosen scalefactor configuration fixed, it binary-searches
//! the 8-bit `global_gain` field for the **smallest** gain (finest
//! quantization) whose quantized `is[576]` satisfies a constraint, using
//! the monotonicity of `|is_i|` in `global_gain`.
//! [`inner_loop::search_magnitude_clamp`] enforces the §2.4.1.7
//! big-values bound (`max|is| ≤ 8191`, [`inner_loop::BIG_VALUES_LIMIT`],
//! the §C.1.5.4.4.2 maximum-value test);
//! [`inner_loop::search_bit_budget`] finds the smallest gain whose
//! **exact** §C.1.5.4.4.5 / §C.1.5.4.4.8 Huffman count
//! ([`inner_loop::exact_bit_count`]) fits a supplied bit budget, and
//! [`inner_loop::search_bit_budget_band_aligned`] does the same but counts
//! the bits of the **wire-representable** SUBDIVIDE (§C.1.5.4.4.6 region
//! boundaries snapped to scalefactor-band edges via
//! [`inner_loop::subdivide_bands`]), so the gain it picks fits the part2_3
//! length the encoder will actually emit. The
//! [`inner_loop::coarse_bit_estimate`] placeholder is retained only for
//! reference. There is still no psychoacoustic model coupling here, no
//! outer (distortion-control) loop, and no scalefactor estimation in this
//! module.
//!
//! The [`stream_encoder`] module wires every Phase 2 primitive
//! together as **Phase 2 step 10** — a top-level [`Mp3Encoder`] that
//! consumes `i16` mono MPEG-1 CBR PCM samples via
//! [`Mp3Encoder::push_samples`] and writes a sequence of complete
//! self-delimiting MP3 frames (header + side-info + main-data slot)
//! to a [`std::io::Write`] sink on [`Mp3Encoder::finish`]. Scope this
//! round: mono / MPEG-1 only (32 / 44.1 / 48 kHz), long blocks,
//! `scalefac_compress = 0`, no CRC, no Xing/Info VBR tag. Validated
//! by an integration test that encodes a 1-second 440 Hz mono sine
//! at 128 kbit/s, re-decodes via the crate's own decode primitives,
//! and asserts PSNR > 20 dB (achieves ~86 dB) after accounting for
//! the chain's 1057-sample group delay.
//!
//! The [`outer_loop`] module adds the **§C.1.5.4.3 outer
//! (distortion-control) loop** — Phase 2 step 11. Wrapping the
//! [`inner_loop`] global-gain search, [`outer_loop::outer_loop_search_long`]
//! iterates per ISO/IEC 11172-3:1993 Annex C Figure C.9.b: for each
//! pass it runs the inner loop, computes the per-band §C.1.5.4.3.3
//! distortion `xfsf[sb]` against the decoder's reconstruction, amplifies
//! every band whose distortion exceeds the supplied `xmin[sb]`
//! threshold by `scalefac_l[sb] += 1`, and re-enters the inner loop;
//! it terminates on the §C.1.5.4.3.6 conditions (no band over
//! threshold, every band already amplified, or the next amplification
//! would exceed the §C.1.5.4.3.6 per-band cap — 15 for `sfb ∈ [0,10]`,
//! 7 for `[11,20]` — restoring the last-good state). The threshold
//! vector is supplied by the caller; this round uses a uniform constant
//! ("psychoacoustic model deferred"). [`Mp3Encoder::new_with_outer_loop`]
//! routes the stream encoder through the outer loop with the
//! corresponding fixed `scalefac_compress = 15` (`slen1=4`, `slen2=3`).
//! As of round 147 the loop also implements §C.1.5.4.3's
//! **`scalefac_scale` escalation** ("If after some iterations the
//! maximum length of the scalefactors would be exceeded … then
//! scalefac-scale is increased to the value 1 thus increasing the
//! possible dynamic range of the scalefactors. In this case the actual
//! scalefactors and frequency lines have to be corrected accordingly"):
//! when an amp step would push a band past its §C.1.5.4.3.6 cap and
//! `scalefac_scale` is still 0, the loop switches to `scalefac_scale =
//! 1` (multiplier 1.0 instead of 0.5, twice the per-step boost) AND
//! halves every in-progress per-band scalefactor (rounded), preserving
//! the colouring factor `2^(mult·sf)` across the switch; the
//! `amplified[]` tracker resets and the loop continues. The escalation
//! fires at most once; the chosen `scalefac_scale` is surfaced on
//! [`outer_loop::OuterLoopResult`] and propagated by the stream encoder
//! into the granule-channel's side-info bit so the decoder applies the
//! matching multiplier.
//!
//! The [`codec_encoder`] module adds Phase 2 step 12: the
//! runtime-context [`Encoder`] trait wiring on top of [`Mp3Encoder`].
//! [`codec_encoder::Mp3CoreEncoder`] implements
//! [`oxideav_core::Encoder`], converting incoming
//! [`AudioFrame`](oxideav_core::AudioFrame) PCM batches into one
//! [`Packet`](oxideav_core::Packet) per emitted MP3 frame on
//! [`Encoder::flush`](oxideav_core::Encoder::flush). The dual-API convention is honoured: the direct
//! [`Mp3Encoder`] factory remains the historical streaming entry
//! point, and [`codec_encoder::make_encoder`] /
//! [`codec_encoder::make_encoder_with_outer_loop`] /
//! [`codec_encoder::make_encoder_with_threshold_in_quiet`] /
//! [`codec_encoder::make_encoder_with_threshold_in_quiet_offset`] /
//! [`codec_encoder::make_encoder_joint_stereo_ms`] /
//! [`codec_encoder::make_encoder_joint_stereo_auto`] /
//! [`codec_encoder::make_encoder_joint_stereo_auto_with_threshold`]
//! expose the `oxideav-core` factory shape — the auto MS/LR
//! per-frame picker (Phase 2 step 20, `Mp3Encoder::new_joint_stereo_auto`)
//! reachable through the trait factory landed as Phase 2 step 21.
//! [`register`] now installs both the container demuxer and this
//! encoder factory in one call.
//!
//! The [`codec_decoder`] module adds the symmetric **decoder-side**
//! Phase 2 step 12: the [`Decoder`] trait wiring on top of the existing
//! decode chain. [`codec_decoder::Mp3CoreDecoder`] implements
//! [`oxideav_core::Decoder`] for mono MPEG-1 Layer III: each
//! [`send_packet`](oxideav_core::Decoder::send_packet) parses one MP3
//! frame, runs the per-granule [`decode_huffman`] → `requantize` →
//! [`alias_reduce`] → [`imdct_granule`] → [`synth_granule`] chain, and
//! makes the resulting interleaved S16 PCM available through
//! [`receive_frame`](oxideav_core::Decoder::receive_frame).
//! [`reset`](oxideav_core::Decoder::reset) wipes the carry-over
//! reservoir + IMDCT overlap + synthesis shift register so the next
//! `send_packet` decodes as if it were the first. The dual-API
//! convention is honoured here too: the direct decode primitives
//! ([`decode_huffman`] / `requantize` / etc.) remain the historical
//! entry point, and [`codec_decoder::make_decoder`] is the
//! `oxideav-core` factory shape. [`register`] now installs both the
//! container demuxer AND both codec factories (encoder + decoder) on a
//! single `CodecInfo` registration.
//!
//! The [`xing_info`] module adds the encoder-side **Xing / Info VBR
//! information-frame** emission (Phase 2 step 13) — the inverse of
//! [`demuxer::parse_xing_info`]. [`xing_info::XingTagSpec`] and
//! [`xing_info::build_xing_info_payload`] write the magic + flag word
//! together with up to four optional fields (`frames`, `bytes`,
//! `toc[100]`, `quality`); [`xing_info::build_info_frame`] bakes the
//! payload into a complete CBR carrier frame (a silent Layer III frame
//! whose main-data slot starts with the magic).
//! [`Mp3Encoder::enable_xing_info`] is the opt-in toggle that prepends
//! the carrier as the first frame of the [`Mp3Encoder::finish`]
//! output, filling in `frames` / `bytes` from post-encode totals when
//! the corresponding flag bit is set and the template field is `None`.
//!
//! The [`crc`] module adds the encoder-side **opt-in §2.4.3.1 / Annex B
//! Table B.5 CRC-16 frame protection** (Phase 2 step 15).
//! [`crc::crc16_bits`] is the raw-bit-stream §2.4.3.1 shift-register
//! primitive (`G(X) = X^16 + X^15 + X^2 + 1`, initial state
//! [`CRC_INITIAL_STATE`] = `0xFFFF`); [`crc::crc16_layer3`] wraps it for
//! the Layer III protected set (header bits 16…31 plus the first 135
//! side-info bits in single-channel mode, or 256 bits in other modes).
//! [`Mp3Encoder::with_protection_bit`] is the opt-in toggle: once on,
//! every emitted audio frame carries the 2-byte CRC slot between header
//! and side-info, sets the wire `protection_bit = 0`, and consumes 2
//! bytes of main-data slot capacity (the §2.4.2.3 frame_len is
//! unchanged). The Xing / Info carrier frame stays CRC-free regardless
//! of the toggle.
//!
//! The [`mixed_classifier`] module adds the encoder-side
//! §2.4.3.4.10.3 **mixed-vs-pure-short PCM-domain classifier**
//! (Phase 2 step 31, r161): the companion to the
//! [`attack_detect::AttackDetector`] that decides on every
//! scheduler-emitted Short granule whether to promote it to mixed
//! (`block_type == 2`, `mixed_block_flag == 1`: lowest 2 subbands
//! long, the rest short). The classifier applies a one-tap
//! moving-average low-pass kernel and compares the per-subframe
//! energies of the low-passed signal — a stable low band warrants
//! the mixed carve-out, a bursting low band warrants pure-short.
//! [`block_type_sm::BlockTypeStateMachine::step_with_mixed`] extends
//! the scheduler with a per-call `prefer_mixed` parameter and
//! returns `(BlockType, bool)`; the legacy
//! [`block_type_sm::BlockTypeStateMachine::step`] delegates with
//! `prefer_mixed = false`. [`Mp3Encoder::enable_auto_block_type_with_mixed`]
//! is the opt-in entry point that wires the classifier into the
//! stream-encoder pre-pass; the resulting mixed emissions take the
//! same forward MDCT path as `force_mixed_blocks` and reuse the
//! r159 [`outer_loop::outer_loop_search_mixed`] primitive via the
//! `gc_template.mixed_block_flag` discriminator.
//!
//! Intensity-stereo encode (§2.4.3.4.9.3) landed in round 284:
//! [`Mp3Encoder::new_joint_stereo_is`] /
//! [`Mp3Encoder::new_joint_stereo_ms_is`] /
//! [`Mp3Encoder::new_joint_stereo_auto_is`] couple the long bands at or
//! above a caller-chosen start band into a combined left-channel
//! magnitude plus a per-band stereo position carried as the right
//! channel's scalefactor (Annex G.2 c) derivation), with the
//! `mode_extension` low bit set on the wire.
//!
//! The remaining Phase 2 work — LSF / VBR decode and LSF / true-VBR
//! encode — is still a later round.
//!
//! [`Encoder`]: oxideav_core::Encoder
//!
//! [`Read`]: std::io::Read
//! [`Seek`]: std::io::Seek
//! [`Decoder`]: oxideav_core::Decoder
//! [`Demuxer`]: oxideav_core::Demuxer

#![warn(missing_debug_implementations)]

// Modules below marked #[doc(hidden)] are internal Layer III plumbing
// (decode/encode pipeline stages), public only so integration tests and
// benches can drive each stage directly; they are not stable API.
#[doc(hidden)] // internal: alias-reduction stage
pub mod alias;
#[doc(hidden)] // internal: polyphase analysis filterbank stage
pub mod analysis;
#[doc(hidden)] // internal: encoder attack-detector stage
pub mod attack_detect;
#[doc(hidden)] // internal: block-type scheduler state machine
pub mod block_type_sm;
pub mod codec_decoder;
pub mod codec_encoder;
#[doc(hidden)] // internal: CRC-16 frame-protection primitives
pub mod crc;
pub mod demuxer;
pub mod encoder;
pub mod frame;
mod framing;
#[doc(hidden)] // internal: Huffman decode/encode stage
pub mod huffman;
#[doc(hidden)] // internal: IMDCT/window/overlap stage
pub mod imdct;
#[doc(hidden)] // internal: inner-loop global_gain search stage
pub mod inner_loop;
pub mod lame_tag;
pub mod main_data;
#[doc(hidden)] // internal: forward MDCT stage
pub mod mdct;
#[doc(hidden)] // internal: mixed-vs-short classifier stage
pub mod mixed_classifier;
pub mod muxer;
#[doc(hidden)] // internal: outer distortion-control loop stage
pub mod outer_loop;
pub mod psy;
pub mod quality;
#[doc(hidden)] // internal: quantization primitive
pub mod quantize;
#[doc(hidden)] // internal: short-block reorder stage
pub mod reorder;
#[doc(hidden)] // internal: requantization stage
pub mod requantize;
#[doc(hidden)] // internal: scalefactor decode stage
pub mod scalefactors;
#[doc(hidden)] // internal: short-block helpers
pub mod short_block;
#[doc(hidden)] // internal: side-information parse stage
pub mod side_info;
#[doc(hidden)] // internal: stereo processing stage
pub mod stereo;
pub mod stream_encoder;
#[doc(hidden)] // internal: polyphase synthesis filterbank stage
pub mod synth;
pub mod xing_info;

#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use alias::{ALIAS_C, alias_ca, alias_cs, alias_reduce};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use analysis::{AnalysisState, C_TABLE, X_LEN, analyze_granule, analyze_row, m_coefficient};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use attack_detect::{
    AttackDetector, AttackDetectorParams, DEFAULT_AMBIENT_LEAK, DEFAULT_ATTACK_THRESHOLD,
    SAMPLES_PER_SUBFRAME, SILENCE_FLOOR as ATTACK_SILENCE_FLOOR, SUBFRAMES_PER_GRANULE,
    granule_subframe_energies, subframe_energy,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use block_type_sm::BlockTypeStateMachine;
pub use codec_decoder::{Mp3CoreDecoder, make_decoder, register_codecs};
pub use codec_encoder::{
    Mp3CoreEncoder, make_encoder, make_encoder_joint_stereo_auto,
    make_encoder_joint_stereo_auto_with_threshold, make_encoder_joint_stereo_is,
    make_encoder_joint_stereo_ms, make_encoder_joint_stereo_ms_is, make_encoder_quality_preset,
    make_encoder_with_outer_loop, make_encoder_with_threshold_in_quiet,
    make_encoder_with_threshold_in_quiet_offset,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use crc::{INITIAL_STATE as CRC_INITIAL_STATE, crc16_bits, crc16_layer3, crc16_layer3_lsf};
pub use demuxer::{
    CODEC_ID_LAYER1_STR, CODEC_ID_LAYER2_STR, CODEC_ID_STR, FORMAT_NAME, Mp3Demuxer, Mp3Tags,
    WAVE_FORMAT_MP3, WAVE_FORMAT_MPEG, XingTag, XingTagId, codec_id_for_layer, open_file_demuxer,
    parse_xing_info, probe, wave_format_for_layer,
};
#[doc(hidden)] // internal: re-export of hidden demuxer helpers
pub use demuxer::{lame_magic_offset, side_info_len};
pub use encoder::{EncodeError, encode_silent_frame, make_silent_header};
#[doc(hidden)] // internal: re-export of hidden encoder framing helpers
pub use encoder::{silent_side_info, write_header, write_side_info};
pub use frame::{
    ChannelMode, Emphasis, Frame, FrameWalker, HeaderError, Layer, ModeExtension, Mp3FrameHeader,
    MpegVersion, parse_header,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use huffman::{
    HuffmanEncodeError, HuffmanError, Mp3HuffmanData, NUM_LINES, PartitionSplit,
    SELECTABLE_BIG_TABLES, big_table_reach, choose_best_count1_table, choose_best_table_for_region,
    count_huffman_bits, count1_bits, decode_huffman, emit_huffman, encode_huffman,
    encoder_region_boundaries, partition_split,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use imdct::{ImdctState, SAMPLES_PER_SUBBAND, imdct_granule};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use inner_loop::{
    BIG_VALUES_LIMIT, ExactBitCount, GAIN_MAX, GAIN_MIN, InnerLoopResult, SubdivideBands,
    coarse_bit_estimate, exact_bit_count, exact_bit_count_band_aligned, max_abs, search_bit_budget,
    search_bit_budget_band_aligned, search_magnitude_clamp, subdivide_bands,
};
pub use lame_tag::{
    DELAY_PADDING_OFFSET_FROM_LAME_MAGIC, LAME_MAGIC_OFFSET_ALL_FLAGS, LAME_TAG_FIELDS_LEN,
    LAME_TAG_FULL_LEN, LameParseError, LameTag, parse_lame_tag,
};
pub use main_data::ReservoirError;
#[doc(hidden)] // internal: re-export of hidden reservoir/main-data plumbing
pub use main_data::{
    AssembledMainData, GranuleChannelData, RESERVOIR_MAX_LSF, RESERVOIR_MAX_MPEG1, ReservoirFrame,
    ReservoirScheduler, ScheduledFrame, assemble_main_data, schedule_reservoir,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use mdct::{
    MdctState, analysis_long_window, analysis_short_window, forward_overlap, mdct,
    window_long_family_analysis, window_short_analysis,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use mixed_classifier::{
    DEFAULT_MIXED_LOW_BAND_STABILITY, MixedClassifier, low_band_stability_ratio, low_pass_granule,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use outer_loop::{
    MIXED_FIRST_SHORT_SFB, MIXED_LAST_LONG_SFB, MIXED_SCALEFAC_L_MAX, OUTER_LOOP_SCALEFAC_COMPRESS,
    OUTER_LOOP_SCALEFAC_COMPRESS_LSF, OuterLoopMixedResult, OuterLoopResult, OuterLoopShortResult,
    OuterLoopStats, SCALEFAC_MAX_HIGH, SCALEFAC_MAX_LOW, SCALEFAC_S_MAX_HIGH, SCALEFAC_S_MAX_LOW,
    band_distortion_long, band_distortion_mixed_long, band_distortion_mixed_short,
    band_distortion_short, outer_loop_search_long, outer_loop_search_long_per_band,
    outer_loop_search_mixed, outer_loop_search_mixed_per_band, outer_loop_search_short,
    outer_loop_search_short_per_band, scalefac_long_upper_limit, scalefac_short_upper_limit,
};
pub use psy::XminThresholds;
#[doc(hidden)] // internal: re-export of hidden psychoacoustic plumbing
pub use psy::{
    DEFAULT_XMIN_DB_TO_OUTER_LOOP_SCALE, STEP5_TONAL_DECIMATION_WINDOW_BARK,
    STEP7_NEARBY_MASKER_DZ_HI_FROM_LINE, STEP7_NEARBY_MASKER_DZ_LO_FROM_LINE,
    decimate_tonal_within_half_bark, masker_above_threshold_in_quiet, masker_at_band,
    masker_in_step7_window_of_line,
};
pub use quality::{QualityPreset, QualityPresetParams};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use quantize::quantize;
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use reorder::reorder;
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use requantize::{PRETAB, requantize, scalefac_multiplier};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use scalefactors::{
    FrameScaleFactors, LONG_SFB, LsfScaleParams, MPEG1_SLEN, MainDataReader, MainDataWriter,
    Reservoir, SHORT_SFB, SHORT_WINDOWS, ScaleFactorError, ScaleFactors, decode_scalefactors,
    lsf_scale_params,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use side_info::{
    BlockType, GRANULES, GRANULES_LSF, GranuleChannel, SIDE_INFO_BYTES_LSF_MONO,
    SIDE_INFO_BYTES_LSF_STEREO, SIDE_INFO_BYTES_MONO, SIDE_INFO_BYTES_STEREO, SideInfo,
    SideInfoError, parse_side_info,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use stereo::process_stereo;
pub use stream_encoder::{
    LSF_L3_BITRATE_LADDER_KBPS, MPEG1_L3_BITRATE_LADDER_KBPS, Mp3Encoder, SAMPLES_PER_FRAME_MPEG1,
    SAMPLES_PER_GRANULE, StreamEncodeError,
};
#[doc(hidden)] // internal: re-export of hidden pipeline-stage items
pub use synth::{
    D_TABLE, PCM_PER_GRANULE, SynthState, n_coefficient, pcm_f32_to_i16, synth_granule, synth_row,
};
pub use xing_info::{
    MAX_PAYLOAD_BYTES as XING_MAX_PAYLOAD_BYTES, XingEmitError, XingTagSpec, build_info_frame,
    build_xing_info_payload, flag_bit as xing_flag_bit,
};

use oxideav_core::RuntimeContext;

/// Crate-local error type. Until the clean-room rebuild lands every
/// public API path returns [`Error::NotImplemented`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[doc(hidden)] // internal: unused scaffold placeholder, not stable API
pub enum Error {
    /// The crate has been reset to a scaffold pending clean-room
    /// rebuild; no decoder or encoder functionality is wired up yet.
    NotImplemented,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "oxideav-mp3: orphan-rebuild scaffold — no codec wired up"
        )
    }
}

impl std::error::Error for Error {}

/// Install the MPEG audio elementary-stream demuxer (and its
/// `.mp3`/`.mp2`/`.mp1` extension + probe entries; it announces a
/// Layer I / II / III stream as codec `mp1` / `mp2` / `mp3`) into the
/// runtime context's container registry, **and** the Layer III [`Encoder`] + [`Decoder`]
/// factories (`oxideav-mp3` mono CBR MPEG-1) into the codec registry.
///
/// Both factories install on a single `CodecInfo` so the codec
/// resolver sees one implementation entry that advertises both
/// capabilities.
///
/// [`Decoder`]: oxideav_core::Decoder
/// [`Encoder`]: oxideav_core::Encoder
pub fn register(ctx: &mut RuntimeContext) {
    demuxer::register_container(&mut ctx.containers);
    // The codec_decoder variant of register_codecs installs BOTH the
    // decoder and the encoder factories on a single `CodecInfo` so
    // the registry holds one implementation entry for the codec.
    codec_decoder::register_codecs(&mut ctx.codecs);
}

oxideav_core::register!("mp3", register);
