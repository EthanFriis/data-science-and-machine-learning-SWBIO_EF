
#installing dependencies/libraries

#Note you need to run this in the terminal if you don't have them installed already!!
#pip install pandas numpy matplotlib seaborn 
#pip install intervaltree
#pip install scikit-learn

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from bisect import bisect_left
from intervaltree import IntervalTree
from pathlib import Path
from urllib.request import urlretrieve
#Find the folder where this Python script is saved.
BASE_DIR = Path(__file__).resolve().parent

#Create folders for downloaded data and results.
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

#ATAC-seq dataset download link from NCBI GEO.
DATA_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/"
    "GSE201nnn/GSE201577/suppl/"
    "GSE201577_BGI_MEFS_mESC.counts.txt.gz"
)

#Save the downloaded dataset in the data folder.
DATA_FILE = DATA_DIR / "ATAC_counts.txt.gz"
#Download the ATAC-seq dataset if it is not already available.
if not DATA_FILE.exists():
    print("Downloading ATAC-seq dataset...")

    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        with open(DATA_FILE, "wb") as output:
            output.write(response.read())

    print("Download complete!")
else:
    print("Using existing ATAC-seq dataset.")
#Basic interogation of the dataset, this gives us column names for use later

#Read the downloaded compressed file into a pandas DataFrame.
df = pd.read_csv(DATA_FILE, sep="\t", compression="gzip")

print(df.head())

print("\nDataset dimensions:")
print(df.shape)


print("\nColumn names:")
print(df.columns.tolist())
#Original study compared two sequencing technologies (BGI, Illumina) between the two cell types Mouse embryonic fibroblasts (MEFs) and mouse embryonic stem cells (mESCs). For this analysis, I decided to focus on the BGI samples (MEF) and mouse embryonic stem cells (mESCs). I only selected the BGI samples so the data is more comparable to eachother
sample_groups = {
    "MEF": [
        "MEFS-C1_BGI",
        "MEFS-C2_BGI",
        "MEFS-C4_BGI"
    ],

    "mESC": [
        "mESCS-C1_BGI",
        "mESCS-C3_BGI",
        "mESCS-C5_BGI"
    ]
}

#Storing the sample column names in a dictionary.

sample_columns = {}

for cell_type, samples in sample_groups.items():

    sample_columns[cell_type] = []

    for sample in samples:

        #Check that the sample exists in the dataset.
        if sample in df.columns:

            sample_columns[cell_type].append(sample)

        else:

            raise ValueError(
                f"Could not find sample: {sample}"
            )

# Print the samples we have identified.
print("\nSamples identified:")
print(sample_columns)
#This code extracts the counts for the previously selected samples.
# The first column contains the identifier for each genomic region.
# We save these identifiers separately.

peak_ids = df.iloc[:, 0].astype(str)

#Select only the six sample columns.
counts = df[
    sample_columns["MEF"] + sample_columns["mESC"]
].copy()

#Convert the counts into numbers.
counts = counts.apply(pd.to_numeric, errors="coerce")

#Replace any missing values with zero.
counts = counts.fillna(0)

#Give the rows meaningful names.
counts.index = peak_ids

print("\nNumber of unique genomic regions:")
print(len(counts))
#Different samples/seq runs will have diferent number of total reads so need to normalise the data to make it comparable between samples.
#We calculate counts per million (CPM) to make samples comparable.

library_sizes = counts.sum(axis=0)

#Divide each count by the total counts in its sample,
#then multiply by one million. \[]
cpm = counts.div(library_sizes, axis=1) * 1000000

print("\nNormalisation complete!")

#Calculates the average accessibility across the three biological replicates for each cell type.

mean_mef = cpm[sample_columns["MEF"]].mean(axis=1)

mean_mesc = cpm[sample_columns["mESC"]].mean(axis=1)

#Put the results into a new DataFrame.
results = pd.DataFrame({
    "MEF_average_CPM": mean_mef,
    "mESC_average_CPM": mean_mesc
})

#mESCs vs MEFs

#Calculate the log2 fold change.
#Positive values mean higher accessibility in mESCs.
#Negative values mean higher accessibility in MEFs.

results["log2FC"] = np.log2(
    (results["mESC_average_CPM"] + 1) /
    (results["MEF_average_CPM"] + 1)
)


#Download of the mouse genome annotation to assign genomic features to the peaks to gain more biological/functional information about what's going on

GTF_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/"
    "Gencode_mouse/release_M25/"
    "gencode.vM25.annotation.gtf.gz"
)

GTF_FILE = DATA_DIR / "gencode.vM25.annotation.gtf.gz"
#Download the gene annotation if it is not already available.
if not GTF_FILE.exists():
    print("Downloading mouse gene annotation...")

    request = urllib.request.Request(
        GTF_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        with open(GTF_FILE, "wb") as output:
            output.write(response.read())

    print("Download complete!")
else:
    print("Using existing mouse gene annotation.")

#GTF files contain information about genes and their genomic locations.

gtf = pd.read_csv(
    GTF_FILE,
    sep="\t",
    comment="#",
    header=None,
    compression="gzip"
)

#Give the columns meaningful names.
gtf.columns = [
    "Chr", "Source", "Feature", "Start",
    "End", "Score", "Strand", "Frame", "Attributes"
]

#Remove 'chr' from chromosome names to match the ATAC-seq dataset as its just numeric in the dataset i.e 1, 2, 3 etc rather than chr1, chr2, chr3.
gtf["Chr"] = gtf["Chr"].str.replace("chr", "", regex=False)

#Create interval trees to store genomic locations.
#Find which features overlap each peak.

promoter_trees = {}
exon_trees = {}
gene_trees = {}

#Store gene start positions for finding the nearest gene.
genes_by_chr = {}

for _, row in gtf.iterrows():

    chromosome = row["Chr"]

    # Extract gene name and gene ID from the GTF attributes.
    attributes = dict(
        re.findall(r'(\S+)\s+"([^"]+)"', row["Attributes"])
    )

    gene_name = attributes.get(
        "gene_name",
        attributes.get("gene_id", "Unknown")
    )

    gene_id = attributes.get("gene_id", "Unknown")

    #Convert GTF coordinates to zero-based coordinates.
    start = int(row["Start"]) - 1
    end = int(row["End"])

    #Only use gene and exon information.
    if row["Feature"] == "gene":

        #Store the gene's genomic location.
        gene_trees.setdefault(
            chromosome, IntervalTree()
        ).addi(start, end, (gene_name, gene_id))

        #Identify the transcription start site (TSS).
        if row["Strand"] == "+":
            tss = start
        else:
            tss = end - 1

        #Define the promoter as 2 kb upstream or downstream of the TSS.
        promoter_start = max(0, tss - 2000)
        promoter_end = tss + 2001

        promoter_trees.setdefault(
            chromosome, IntervalTree()
        ).addi(
            promoter_start,
            promoter_end,
            (gene_name, gene_id)
        )

        #Save the TSS for nearest-gene calculations.
        genes_by_chr.setdefault(chromosome, []).append(
            (tss, gene_name, gene_id)
        )

    #Store exon locations separately.
    elif row["Feature"] == "exon":

        exon_trees.setdefault(
            chromosome, IntervalTree()
        ).addi(start, end, (gene_name, gene_id))


#Sort genes by their TSS positions.
for chromosome in genes_by_chr:
    genes_by_chr[chromosome].sort()


#Annotates each ATAC=seq peak with its genomic feature, the closest gene and distance to the TSS.

def annotate_peak(chromosome, start, end):

    #Convert peak coordinates to integers.
    start = int(start) - 1
    end = int(end)

    midpoint = (start + end) // 2

    #Find genes whose TSS is closest to this peak.
    chromosome_genes = genes_by_chr.get(chromosome, [])

    if not chromosome_genes:
        return pd.Series({
            "Feature": "Unknown",
            "Associated_gene": "Unknown",
            "Distance_to_TSS": np.nan,
            "Candidate_enhancer": False
        })

    tss_positions = [
        gene[0] for gene in chromosome_genes
    ]

    position = bisect_left(tss_positions, midpoint)

    #Check the nearest TSS on either side of the peak.
    candidates = chromosome_genes[
        max(0, position - 1):min(len(chromosome_genes), position + 1)
    ]

    nearest_gene = min(
        candidates,
        key=lambda gene: abs(gene[0] - midpoint)
    )

    nearest_tss, nearest_name, nearest_id = nearest_gene
    distance = abs(nearest_tss - midpoint)

    #Find overlapping genomic features.
    promoters = promoter_trees.get(chromosome, IntervalTree())
    exons = exon_trees.get(chromosome, IntervalTree())
    genes = gene_trees.get(chromosome, IntervalTree())

    overlapping_promoters = promoters.overlap(start, end)
    overlapping_exons = exons.overlap(start, end)
    overlapping_genes = genes.overlap(start, end)

    #Classify the peak.
    if overlapping_promoters:

        feature = "Promoter"
        associated_gene = next(
            iter(overlapping_promoters)
        ).data[0]

    elif overlapping_exons:

        feature = "Exon"
        associated_gene = next(
            iter(overlapping_exons)
        ).data[0]

    elif overlapping_genes:

        feature = "Intron"
        associated_gene = next(
            iter(overlapping_genes)
        ).data[0]

    else:

        feature = "Intergenic"
        associated_gene = nearest_name

    #Distal accessible peaks are potential enhancer candidates.
    #Note that this does not confirm that they are functional enhancers.
    candidate_enhancer = (
        distance > 2000 and feature != "Promoter"
    )

    return pd.Series({
        "Feature": feature,
        "Associated_gene": associated_gene,
        "Distance_to_TSS": distance,
        "Candidate_enhancer": candidate_enhancer
    })


#Apply the annotation to every genomic peak.
peak_annotations = df[
    ["Chr", "Start", "End"]
].apply(
    lambda row: annotate_peak(
        row["Chr"],
        row["Start"],
        row["End"]
    ),
    axis=1
)
 
#Match the annotations to the existing results using Geneid.
peak_annotations.index = df["Geneid"].astype(str)

#Remove previous annotations if they already exist.
results = results.drop(
    columns=[
        "Feature",
        "Associated_gene",
        "Distance_to_TSS",
        "Candidate_enhancer"
    ],
    errors="ignore"
)

#Add the updated annotations.
results = results.join(peak_annotations)


#Next set of code sorts the results by the absolute size of their log2 fold change to identify the regions with the largest accessibility differences between mESCs and MEFs.

results["absolute_difference"] = results["log2FC"].abs()

results = results.sort_values(
    by="absolute_difference",
    ascending=False
)

print("\nTop 10 regions with the largest accessibility differences:")
print(results.head(10))


#Saves the annotated results

results.to_csv(
    RESULTS_DIR / "annotated_accessibility_results.csv"
)

#Select the five regions with the highest accessibility in mESCs.
top_positive = results.nlargest(5, "log2FC")

#Select the five regions with the highest accessibility in MEFs.
top_negative = results.nsmallest(5, "log2FC")

#Combines the two groups.
top_10 = pd.concat([top_positive, top_negative])

#Create gene and feature labels.
top_10["Region"] = (
    top_10["Associated_gene"].astype(str)
    + " ("
    + top_10["Feature"].astype(str)
    + ")"
)

# Assign colours.
bar_colours = [
    "royalblue" if value > 0 else "darkorange"
    for value in top_10["log2FC"]
]

# Create the chart.
plt.figure(figsize=(11, 7))

plt.barh(
    top_10["Region"],
    top_10["log2FC"],
    color=bar_colours
)

plt.axvline(0, color="black", linewidth=1)
plt.gca().invert_yaxis()

plt.title("Largest Differences in Chromatin Accessibility")
plt.xlabel("Log2 fold change (mESC compared with MEF)")
plt.ylabel("Genomic region")

from matplotlib.patches import Patch

legend_items = [
    Patch(facecolor="royalblue", label="Higher accessibility in mESCs"),
    Patch(facecolor="darkorange", label="Higher accessibility in MEFs")
]

plt.legend(handles=legend_items, loc="lower right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "top_10_accessibility_differences.png",
    dpi=300
)

plt.show()
#PCA Analysis

#Transpose the data so samples are rows and genomic regions are columns.
pca_data = cpm.T

#Log transform the CPM values.
pca_data = np.log2(pca_data + 1)

#Standardise the data.
scaled_data = StandardScaler().fit_transform(pca_data)

#This runs the PCA.
pca = PCA(n_components=2)
pca_results = pca.fit_transform(scaled_data)

#Store the PCA results in a dataframe.
pca_df = pd.DataFrame(
    pca_results,
    columns=["PC1", "PC2"],
    index=pca_data.index
)

#Add the cell type information.
pca_df["Cell type"] = [
    "MEF" if sample in sample_columns["MEF"] else "mESC"
    for sample in pca_df.index
]

#Plot the PCA.
plt.figure(figsize=(8, 6))

for cell_type, colour in [("MEF", "darkorange"), ("mESC", "royalblue")]:
    subset = pca_df[pca_df["Cell type"] == cell_type]

    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=cell_type,
        color=colour,
        s=100
    )

    #Add sample labels.
    for sample, row in subset.iterrows():
        plt.annotate(sample, (row["PC1"], row["PC2"]))

#Add axis labels showing the percentage of variation explained.
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")

plt.title("PCA of Chromatin Accessibility")
plt.legend(title="Cell type")
plt.tight_layout()

#Saves the graph to previous results directory.
plt.savefig(
    RESULTS_DIR / "PCA_accessibility.png",
    dpi=300
)

plt.show()

print("\nScript ran successfully! All analysis steps completed.")