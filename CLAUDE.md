# Blackbody radiation lab

Student lab project: measure thermal radiation from a tungsten block in a furnace (800-1200 °C) with a
StellarNet BLUE-Wave VIS-25 fiber spectrometer, and extract physical quantities and relations from the spectra. The setup was built by the
students with their instructor; there is no official lab manual.

**Status:** setup built, all measurements done. All methods in `docs/analysis_plan.md` were computed by
`scripts/analysis.py`; results and figures are explained in `docs/results.md` and await the user's review. The final deliverable
is a presentation, which is not being worked on yet.

## Working rules
- Never invent experimental details. If something is missing or contradictory, ask the user and record it in
  `docs/open_questions.md`.
- Keep apart: what the user said, what was read from the files, and general physics knowledge.
- Python only. Code, comments in code, plot titles and axis labels in English.
- Plans, notes, questions and conversation in Hebrew. This file in English.
- Never modify `data/raw/`. Write processed output elsewhere.
- Every new assumption goes in `docs/assumptions.md`, every error source in `docs/errors.md`.
- Never tune the data to the theory. Corrections must come from a source independent of Planck (measurement file,
  datasheet, device calibration). No free scale factors, no self-calibration through Planck. Show what does not fit.
- Instructor's focus: ratios and curve shapes, not absolute intensities. Prefer quantities in which a multiplicative
  factor cancels.
- The furnace temperature is an upper limit for the tungsten temperature. State it whenever it is used as the tungsten T.
- A shape fit may have one free amplitude per spectrum (absolute throughput is unknown). No other free factors.
- Before delivering an answer that includes edits, results or proposals, run the `instructions-checker` agent
  (`.claude/agents/`) on the draft and fix what it finds.
- Git: work directly on `main`, never create other branches.
- Do not reopen topics listed as dropped in `docs/assumptions.md`.
- When the user answers an open question, update the relevant doc and remove the question.

## Read before working
- `docs/experiment.md` - setup and procedure
- `docs/assumptions.md` - single place for all assumptions and their status
- `docs/errors.md` - single place for error sources, their size and treatment
- `docs/data.md` - file format, integration times, saturation, known problems. Read before touching data.
- `docs/instrument.md` - spectrometer specs, settings and what they imply
- `docs/physics.md` - variables, equations and relations (part A), background (part B). Checked by `scripts/check_physics.py`
- `docs/analysis_plan.md` - agreed directions and proposed ones
- `docs/results.md` - results and figures of every method, with explanations
- `docs/open_questions.md` - unresolved issues
- `docs/references/` - manufacturer PDFs (spectrometer manual, detector datasheet, efficiency curve)

## Easy to get wrong
- 1200 °C is saturated (counts = 65535) over wide ranges; mask those points.
- Integration time differs between files. Normalise only after subtracting background.
- The 1 ms files (1100, 1150, 1200 °C) are about 9x too bright relative to the 18 ms files. The cause is unknown
  and the instructor considers it irrelevant: do not investigate or correct it. Same-wavelength ratios are valid only
  within one integration-time group; ratios between wavelengths of one spectrum are valid for all files.
- The Planck peak (about 2.0-2.7 um) is outside the measured range. The maxima and dips in the raw spectra come
  from the instrument response, not from blackbody physics. Do not apply Wien's displacement law to them.
- One CCD covers the whole range (not several detectors) and its sensitivity falls steeply towards 1000 nm. When
  comparing a spectrum's shape with Planck, divide (not multiply) the net counts by the Sony ILX511 and ILX511B
  datasheet curves (`data/reference/`); their difference is the uncertainty. Do not pick a curve because it matches
  Planck better. At a single wavelength the sensitivity cancels between temperatures; in a wide-band integral it does
  not cancel exactly.
- An additive background never cancels in a ratio. Always subtract it first.
- An integral over a fixed band does not follow T^4 (about T^12.7 here).
- Drop the last sample of every file (1161.5 nm); it is an artefact.
