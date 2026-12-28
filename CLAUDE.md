# Blackbody radiation lab

Student lab project: measure thermal radiation from a tungsten block in a furnace (800-1200 °C) with a
StellarNet BLUE-Wave VIS-25 fiber spectrometer, and extract physical quantities and relations from the spectra. The setup was built by the
students with their instructor; there is no official lab manual.

**Status:** setup built, all measurements done. Current goal: analyse the data in as many relevant ways as
possible. The final deliverable is a presentation, which is not being worked on yet.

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
- Working assumption for now: the tungsten is at the furnace temperature.
- Git: work directly on `main`, never create other branches.
- Do not reopen topics listed as dropped in `docs/assumptions.md`.
- When the user answers an open question, update the relevant doc and remove the question.

## Read before working
- `docs/experiment.md` - setup and procedure
- `docs/assumptions.md` - single place for all assumptions and their status
- `docs/errors.md` - single place for error sources, their size and treatment
- `docs/data.md` - file format, integration times, saturation, known problems. Read before touching data.
- `docs/instrument.md` - spectrometer specs, settings and what they imply
- `docs/physics.md` - formulas and the measurement model
- `docs/analysis_plan.md` - agreed directions and proposed ones
- `docs/open_questions.md` - unresolved issues
- `docs/references/` - manufacturer PDFs (spectrometer manual, detector datasheet, efficiency curve)

## Easy to get wrong
- 1200 °C is saturated (counts = 65535) over wide ranges; mask those points.
- 800 °C has two files. Use `800CLowIntegrationTime.SSM` (87 ms, unsaturated), via `scripts/raw_files.py`. The old
  `800C.SSM` (1000 ms, saturated) is only for the repeat check. They disagree by 14-25%, depending on wavelength;
  do not hide this.
- Integration time differs between files. Normalise only after subtracting background.
- The 1 ms files (1100, 1150, 1200 °C) are about 9x too bright relative to the 18 ms files. Likely cause: all files
  use XTiming 3, for which the manual requires >= 30 ms, so the nominal 1 ms is probably not the real exposure. Not
  confirmed. Use the nominal time, show the mismatch, and compare these files only with each other.
- The Planck peak (about 2.0-2.7 um) is outside the measured range. The maxima and dips in the raw spectra come
  from the instrument response, not from blackbody physics. Do not apply Wien's displacement law to them.
- One CCD covers the whole range (not several detectors) and its sensitivity falls steeply towards 1000 nm. Correct it
  with the Sony ILX511 and ILX511B datasheet curves (`data/reference/`); their difference is the uncertainty. Do not
  pick a curve because it matches Planck better.
- Drop the last sample of every file (1161.5 nm); it is an artefact.
