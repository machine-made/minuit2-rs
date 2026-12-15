# 51 Peg b radial-velocity source

- Source URL: https://iopscience.iop.org/article/10.3847/1538-3881/ae6cfa/pdf
- Citation: Morgan et al. (2026), *An Outer Giant Planet or Brown Dwarf in the 51 Pegasi System?*, The Astronomical Journal 172, 60, https://doi.org/10.3847/1538-3881/ae6cfa. Table 1 lists 27 new APF and HIRES relative radial velocities of 51 Peg with BJD times and uncertainties.
- Licence: [CC BY 4.0](https://doi.org/10.3847/1538-3881/ae6cfa) as stated in the article PDF.
- Source SHA-256: `4cd6410a9e9571d21c4d65e70646af7243b61f707cf53958b6c560f6b893ce2c`.
- Reduction: `python3 scripts/astro/reduce.py` (needs pdftotext). Extract Table 1 rows from the PDF text, subtract JD 2450000 from BJD, and record hires_flag 1 for HIRES rows and 0 for APF rows. APF and HIRES have separate zero points: Morgan et al. fit one offset per instrument, and the fit here has one HIRES offset parameter.
