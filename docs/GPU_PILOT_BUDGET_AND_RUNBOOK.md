# AREWA AI — GPU pilot budget and safe runbook

## Purpose

This guide explains how to run a short, cost-controlled cloud GPU pilot. It does not authorize or start paid compute. Do not launch a paid Job or upgrade a Space until the account owner has reviewed the displayed price and explicitly approved the spend.

## Recommended first accelerator

For the first real-data foundation pilot, use one NVIDIA A100 with 80 GB VRAM if it is available at the quoted price. Hugging Face currently lists the A100 large hardware at **$2.50/hour** for Spaces. Confirm the live price in the account UI before launch; provider prices and availability can change.

An L40S 48 GB option may be a lower-cost alternative where the selected service offers it, but confirm that the model and batch configuration fit its VRAM.

## Billing model

- Hugging Face Jobs are billed by the minute while a Job is Starting or Running; build time is not billed.
- GPU Spaces are billed by the minute while Starting or Running, even when nobody is actively using the Space.
- A paused/cancelled Job or a Space switched back to CPU Basic/paused stops GPU runtime charges.
- A positive compute-credit balance is required for Jobs. Subscription credits, if included in the account plan, may contribute to that balance.
- This is usage billing, not a one-time GPU activation fee. Separate storage or other service charges may apply; check the provider's billing page.

Official references:
- https://huggingface.co/docs/hub/jobs-pricing
- https://huggingface.co/docs/hub/spaces-gpus
- https://huggingface.co/docs/hub/spaces-overview

## Conservative first pilot

1. Use only video clips that the project owner owns or is licensed to use.
2. Prepare and validate the train/validation manifests before renting compute.
3. Run `python -m tools.foundation_preflight --config configs/foundation_pilot.json`.
4. Confirm the preflight reports READY and that CUDA is visible.
5. Set a short Job timeout (for example, 30 minutes) and an explicit maximum spend before launch.
6. Start with the existing 64x64, 8-frame, batch-size-1 pilot configuration; do not scale resolution or batch size on the first run.
7. Record the run ID, hardware, duration, training loss, validation loss, checkpoint path, and sample-output review.
8. Cancel the Job immediately after the pilot or if it exceeds the approved budget.
9. Review actual usage in the billing dashboard before any longer run.

## Cost examples at $2.50/hour

These are estimates for A100 runtime only, assuming the listed rate remains available:

| Runtime | Estimated GPU charge |
|---|---:|
| 10 minutes | $0.42 |
| 30 minutes | $1.25 |
| 1 hour | $2.50 |
| 2 hours | $5.00 |
| 5 hours | $12.50 |

Actual billing is computed by the minute. Taxes, storage, data transfer, and other service charges are not included.

## Stop/go criteria

Do not start a paid pilot until all are true:
- the owner has explicitly approved a maximum dollar amount;
- the account has sufficient credits/payment method configured;
- dataset rights and attribution requirements are documented;
- train and validation clips are separate by source video;
- preflight passes and CUDA is detected;
- a timeout and cancellation procedure are ready.

A passing CPU CI smoke test is not evidence of successful video training. Task 1 is complete only after a real-data GPU run finishes, its checkpoint reloads, validation metrics are recorded, and generated samples are inspected.
