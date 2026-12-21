---
name: qwen4-source
description: Plan direct text compression of Qwen4-35B-A3B from the pinned BF16 source. Advice only.
---

Verify the original 1,102 text tensors and tokenizer against the pinned source. Include all 40 layers, 10,240 routed experts and 128 n-gram shards. Leave vision and multi-token prediction outside this text comparison.

For lower disk use, use scripts.qwen4_df11_inputs with the original replay records, then sdk.capture_qwen4_df11 to stream original Qwen ranges into a lossless teacher cache. Verify the decoded BF16 digests before calibration. Plan and train from that directory. Use scripts.qwen4_source_stream --df11 for offline development. Keep teacher bytes, unpacked student bytes and transport bytes separate. Never multiply the teacher and quantisation savings.

For each frozen direct student compare sdk.pack_qwen4_df11 with and without rans=True in separate directories. DFloat11 covers remaining BF16 spans. rANS can also compress the packed codes and scale bytes. Verify both archives against the same manifest and restore the smaller one before reporting savings. A smaller archive alone gives no runtime memory or throughput measurement.

Use six calibration windows to fit binary and ternary expert rows against BF16 outputs. Use the other two for development. Compare steps=0 with learned rotations at the same budget and seed. Record experts without routes and pairs that fell back to fixed weights.

To isolate angle learning, compare sdk.train_qwen4_source with learn_rotation=False and True at steps=16 in separate runs. Keep seed and bytes fixed. On layer 0, testing 48 documents with three different calibration sets favoured fixed angles twice and learned angles once. Vary the calibration examples and measure other layers before choosing.

For mixed selection, compare_rotations=True fits both at matching steps and keeps the better gate/up and down pair per expert on development data. Budget for two fits. Test the resulting model on separate inputs. Never treat a selection win as evidence of lower perplexity.

For a diagnostic cache, compare fixed QAT with and without refinement_rounds=2 and refinement_moves=8, then test each with and without jointly fitted expert gains. The development recipe uses 16 steps, 22 fitting windows, 64 slots per expert and two separate selection windows. The extra 16 fitting windows come from the start of the development set. Exclude them from all comparisons. Use sdk.recover_qwen4_source for gain calibration and optional refitting. A comparison of sign, trellis10 and trellis10_refined must include codebook bytes.

Use sdk.review_qwen4_interventions(summary, sha256=pin) on the paired development study. Compare both single changes and the combination. Report the interaction in nats with the paired interval. A sparse table probe needs a complete export and reload before confirmation. Label the measured package with sdk.qwen4_name, including its manifest hash in the record. Keep RQ1 through RQ8 as planning tiers.

In the direct 11 GB study, expert quantisation accounted for 85.4% of excess log loss across 16 reused development windows. Fitting gains improved 15 of 16 windows. The extra effect of fitting gains with the refined trellis table remained uncertain. For the next study, prioritise the routed experts. Compare fixed 16-step QAT plus gains against gains alone and then add discrete refinement at matched bytes. Treat the 48-window layer-zero interaction as a hypothesis for other layers. See docs/qwen4_combinations_2026_12_15.md.

Lower expert NMSE means closer outputs on those activations. Measure perplexity separately. Reload the packed research model with the Python Student loader and count all bytes including the table, tokenizer and metadata. This package cannot load directly into llama.cpp as GGUF.

For a direct model with 22-window gain recovery, use scripts.qwen4_gain_search to compare Bayesian and seeded random proposals at equal cost. Pass the pinned search.json to sdk.review_qwen4_gain_search(summary, sha256=pin). Its next_experiments are unmeasured proposals. Only development windows 16–23 may enter that search. Use sdk.export_qwen4_gain_profile to fold the chosen gains into the original once. Check the actual exported model and its parent against BF16 on windows 32–63 using scripts.qwen4_gain_compare. Never send those scores into the proposal loop. See docs/bayesian_optimisation.md.

For the separate 11,994,454,509-byte experiment, call sdk.plan_qwen4_matched(cache) and inspect the projected bytes. This budget differs from the smaller sign-table plans. Use sdk.run_qwen4_matched(cache, records=records, output=new_dir) with the original BF16 or DF11 cache and the pinned rotation-dev.json. It quantises all 40 layers from source. No hybrid weights are inputs. Compare direct IQ against teacher-guided fixed and learned rotations on twelve sampled experts before considering sparse replacements. Count any overlay and gains at full size. Use sdk.review_qwen4_matched(search, sha256=pin) with study/search.json for new proposals. Only windows 0–47 may influence selection. Treat windows 48–63 and the separate domain checks as reporting only. Label the result as a Python research package. See docs/qwen4_source_sdk.md.

For a completed in-budget sign-table run, call sdk.review_qwen4_source(run, manifest_sha256=pin) with the digest retained at export. Use development, coverage and next_experiments for the next proposal. A review starts no training.

Select on development results only. Compare paired perplexity, top-64 plus tail teacher KL, top-1 agreement and top-8 routing overlap. Check n-gram lookup parity. Keep published release results separate.

Replay the coding cases on a compatible generation backend with repetition protection off, including proxy seeds 1, 17 and 42. Reject exact cycles and new capped copies. Mark this check unverified if the backend is missing.

Freeze one candidate before opening fresh holdouts. Use qwen4_source_holdout to reserve 512 documents and their token windows in the original shared ledger. Repeat --exclude-lock for each prior lock to filter shared 13-token spans. Score the frozen package against BF16 and verify the receipt on the ledger host.

Require the perplexity increase and its one-sided 95% upper bound both below 2%. Keep confirmation text, losses and scores out of optimisation and agent feedback. Never reuse a reservation for a changed candidate.
