# 51 Peg b radial-velocity source

- Source URL: https://iopscience.iop.org/article/10.3847/1538-3881/ae6cfa/pdf
- Citation: *An Outer Giant Planet or Brown Dwarf in the 51 Pegasi System?* (2026), The Astronomical Journal 172, 60, https://doi.org/10.3847/1538-3881/ae6cfa. Table 1 lists 27 new APF and HIRES relative radial velocities of 51 Peg. Table 1 gives BJD times. Table 1 gives uncertainties. The first column of the reduced table is the BJD time minus 2450000.
- Licence: [CC BY 4.0](https://doi.org/10.3847/1538-3881/ae6cfa) as stated in the article PDF.
- Source SHA-256: `4cd6410a9e9571d21c4d65e70646af7243b61f707cf53958b6c560f6b893ce2c`.
- Reduction: The reduction script in this repository rebuilds all five tables in one run. It needs numpy and pdftotext. It downloads each source. It reads downloaded sources from a local directory when given an input directory. Extract the Table 1 rows from the PDF text. Subtract 2450000 from each BJD time. Record a hires flag of 1 for HIRES rows. Record a hires flag of 0 for APF rows. The source article fits one velocity offset per instrument. The fit here has one HIRES offset parameter.
