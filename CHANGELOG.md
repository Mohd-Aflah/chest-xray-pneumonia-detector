# Changelog

All notable changes to this project are written down here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No numbered version has been released yet, so the earlier entries are grouped by the date of their commits.

## [Unreleased]

### Fixed

- `Model.predict` gave a score to a list of any length, even an empty one, and did not say that anything was wrong. It now refuses anything that is not 64 by 64 values. The page always passed the right size, so nothing changes there

### Added

- Tests that the score is the average of the heatmap plus a constant, and that a change in one corner of the picture moves the heatmap in that corner only (`test/heatmap.test.js`)
- More tests for what a threshold means: flags, the curve and how far a flag can be believed (`test/weigh.test.js`)
- Tests that check the figures in `README.md` and `docs/PAPER.md` against `model/model.json` and `model/scores.json` (`test/texts.test.js`)
- A test that the page has every element the script looks up (`test/page.test.js`)
- `CHANGELOG.md`, `CONTRIBUTING.md` and `SECURITY.md`

### Changed

- The files table in the documentation names the `test/` folder, not one test file

## 2026-12-31

### Changed

- The project has its own look and new pictures

## 2026-12-30

### Added

- A research paper about the project, `docs/PAPER.md`, linked from the documentation
- Documentation pages inside the site, built from `README.md` and `docs/` by `site/build.mjs`
- The scores of both hospitals, counted in steps in `model/scores.json`, so that any threshold can be tried
- A page to set the threshold and compare the two hospitals (`src/weigh.js`)

### Changed

- The site was rebuilt as a tool with its documentation inside
- Generated documentation pages are left out of the search for repeated code

## 2026-12-29

### Added

- A test of the published model on X-rays from another hospital, with its workflow, its results in `model/model.json` and a part of the page that shows them
- Tests on every push
- The project's own address, xray.aflah.xyz

### Changed

- The code was formatted with Prettier
- The X-rays of the other hospital are downloaded over HTTPS only

### Fixed

- A repeat run of the other hospital workflow with the same results now passes

## 2026-12-28

### Added

- Chest X-ray pneumonia detector with training code and heatmaps: the network in plain JavaScript, the page, the trained model and six test X-rays
