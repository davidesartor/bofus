# JCGS submission notes

## Template
`template/jcgs_template.tex` is the JCGS example template from Overleaf
("Journal of Computational and Graphical Statistics Example", provided by the
journal as of 2015-09-02, CC BY 4.0):
https://www.overleaf.com/latex/templates/journal-of-computational-and-graphical-statistics-example/hyjbyfybygdx

It is a plain `article` file, no class or style files:
- 12pt article, `natbib`, margins via `\addtolength`
- `\blind` toggle: 0 = title block with authors, 1 = anonymous title only
- `\spacingset{1}` for front matter, `\spacingset{1.45}` for the body
- abstract, then "7 or fewer keywords"
- a SUPPLEMENTAL MATERIALS block before the references, one `\item` per file
  (code package, data sets), each with a short description and file type

`main.tex` follows this layout.

## Guidelines: confirmed vs. still to check
The Taylor & Francis instructions page
(https://www.tandfonline.com/action/authorSubmission?journalCode=ucgs20&page=instructions)
refuses automated access (HTTP 403), so the current policy has NOT been verified.
Open it in a browser and fill in the unchecked items.

Known from secondary sources (confirm):
- [ ] Abstract at most 200 words (ASA style guide, older)
- [ ] Code and data submitted as online supplements (JCGS expects this per
      https://arxiv.org/abs/2209.15602)
- [ ] At most 7 keywords (template placeholder)

Still unknown:
- [ ] Page / length limit for the main text
- [ ] Single- vs double-anonymous review (decides `\blind` and how we cite the NeurIPS paper)
- [ ] Reference style / .bst (template uses inline natbib author-year; we use `agsm`)
- [ ] Reproducibility review process and what the code supplement must contain
- [ ] Figure format requirements
- [ ] Submission system
