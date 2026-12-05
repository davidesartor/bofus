# JCGS submission notes

Source: JCGS "Instructions for authors" (Taylor & Francis, updated 10-06-2026),
saved from the journal page as a PDF.
Template: `template/` holds the official zip, https://files.taylorandfrancis.com/ucgs-template.zip
(template.tex/.qmd/.pdf, agsm.bst, example bib and figures; build files dropped).
ASA style guide for references: https://files.taylorandfrancis.com/asa-style-guide.pdf

## Template conventions (template.tex)
- `\anon` = 1 shows authors and acknowledgments, 0 gives the anonymized version.
- Body spacing `\spacingset{1.8}`, "DON'T change the spacing!", about 26 lines per page.
- Abstract "200 or fewer words"; keywords "3 to 6 keywords, that do not appear in the title".
- Ends with numbered sections "Disclosure statement" and "Data Availability Statement",
  then an unnumbered SUPPLEMENTARY MATERIAL list, then the bibliography (natbib, agsm.bst
  supplied, any style allowed).
- In an anonymized version, do not identify authors indirectly ("Smith et al. (2009)
  showed", not "we showed").

## Scope
Articles or Short Technical Notes. Principal criterion: strength of the contribution to
computational statistics and/or data visualization. Write for readers with a strong
statistics background who are not experts in computing. Theory is welcome if relevant
to computational statistics and illustrated by practical applications.

## Review
- Single-anonymous by default, double-anonymous on request (`\blind` = 0 by default).
- PDF for initial submission, plus LaTeX sources as one zip marked "LaTeX Source Files".
  The PDF goes in as "Manuscript - with author details" (or "- anonymous").
- Submission through the Taylor & Francis Submission Portal. Crossref originality check.
- Conference papers: allowed, but the journal version must be more substantial and
  complete, written for a statistical audience, not violate copyright, and must cite the
  conference paper. **The cover letter must say what is new relative to the NeurIPS paper
  and whether that paper is copyrighted.**
- Unpublished papers / tech reports cited and needed for review: upload as
  "Supplements for Review".

## Length
About 8,000 words, roughly 35 double-spaced pages (26-27 lines per page), **including all
appendices, references, tables and figures**. Over-long papers are discouraged.

## Formatting
- 8.5 x 11 in, double-spaced throughout (keywords and references too), margins >= 1 in,
  font >= 12 pt, pages numbered consecutively.
- LaTeX "article" style, no special macros. BibTeX encouraged; **submit the .bbl file**.
- Abstract, then 3 to 6 keywords or phrases in alphabetical order.
- Order: title page; abstract; keywords; intro, methods, results, discussion;
  acknowledgments; declaration of interest; references; appendices.
- Figures and tables numbered with Arabic numerals, placed in the body right after
  first reference (not at the end). On acceptance: LaTeX/plain text plus a separate file
  per figure. Figures 1200 dpi line art / 600 grayscale / 300 color; formats PS, JPEG,
  TIFF (others: see T&F electronic artwork document).
- Tables must be understandable without the text; supply editable files.
- American spelling; double quotation marks; SI units.
- References: ASA style guide. Abstract at most 200 words (template).

## Required statements and items
- [ ] Full names, affiliations (ORCiDs) on the cover page; corresponding author
- [ ] CRediT roles at submission
- [ ] Funding statement (or "no funding was obtained")
- [ ] Disclosure statement ("The authors report there are no competing interests to declare.")
- [ ] **Declaration of generative AI use** in research and manuscript preparation
- [ ] Code and datasets as online supplements (expected; published via Figshare)
- [ ] Optional: video abstract, image descriptions (alt text)

## Charges
No submission or page charges. Color online is free; color in print is $400 per figure
($75 each beyond 4). Open access optional via APC.
