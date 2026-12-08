Digitized current limits on the compact-object abundance, digitized for the
GW-Space "Voyage 2050" lensing chapter (copied on 2026-11-12).
Columns: mass [Msun], f_c (CSV with one header line; extra columns are the PDF
coordinates of the vector extraction and are not used).

ufd_heating_2311.07654.csv        Graham & Ramani, arXiv:2311.07654 (PRD 110,
                                  075011): heating of stars in ultrafaint
                                  dwarfs. Source file
                                  lensing_compact_dm/lensing_compact_dm_fc_limit_2311_07654.csv
radio_lensing.csv                 millilensing of compact radio sources, as
                                  drawn in the summary figure of 2311.07654
                                  (curve "Radio Lensing"). Source file
                                  lensing_compact_dm/lensing_compact_dm_radio_lensing.csv
disk_heating.csv                  heating of the Galactic disk, same figure.
                                  Source lensing_compact_dm/lensing_compact_dm_disk_heating.csv
gc_disruption.csv                 disruption of globular clusters, same figure.
                                  Source 2311_07654_moneyplot_digitized_curves/GC_disruption.csv
                                  (points follow the path, not sorted in mass)
wide_binaries_ufd_2509.04555v2.csv  Shariat, El-Badry et al., arXiv:2509.04555v2:
                                  wide binaries in Bootes I (JWST). Source
                                  fc_limit_2509.04555v2.csv. Ends at the frame
                                  of the published plot (1e3 Msun, f = 1e-3).
SNe_DES.txt                       Shah et al. (DES), arXiv:2410.07956 (MNRAS
                                  536, 946): magnification of the DES 5-yr
                                  type Ia supernovae, f < 0.12 at 95% c.l.
                                  above 0.03 Msun. Two columns separated by
                                  spaces, no header. Source file SNe_DES.txt
                                  (same as lensing_compact_dm/
                                  lensing_compact_dm_sne_ia.txt). The last
                                  point is at 1e4 Msun; the figure extends
                                  the limit flat to higher masses.

Used by scripts/fig_lsd_vs_pairs.py (radio_lensing.csv and SNe_DES.txt by
default, the dynamical limits only with DYN=1).
