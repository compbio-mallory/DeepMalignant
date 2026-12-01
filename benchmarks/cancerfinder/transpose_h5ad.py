import sys
import scanpy as sc

infile, outfile = sys.argv[1], sys.argv[2]
adata = sc.read_h5ad(infile)
adataT = adata.T
adataT.write(outfile)

print("Wrote:", outfile)
print("Shape:", adataT.shape)
