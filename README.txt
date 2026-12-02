CellGPT Atlas - Vercel package

Deploy this folder as a static site (no build step).

Automatic link to the open-slide pipeline:
  The page looks for data/live_results.csv each time it opens.
  When the Colab notebook pushes that file into the data/ folder of the site's
  GitHub repository, Vercel redeploys and the Atlas shows the new slides.
  If the file is absent the page behaves as before.

data/wdbc.csv is the public UCI WDBC table (DOI 10.24432/C5DW2B, CC BY 4.0).
