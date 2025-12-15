# Instructions to follow to all the steps from Downloading the Data to Executing the Code
# Unsupervised Cell Morphology Analysis

A computational pipeline for analyzing cell morphology from CRISPR perturbation experiments using unsupervised machine learning techniques including PCA, K-Means, and hierarchical clustering.

## Overview

This repository contains code for processing and analyzing cell painting images from the JUMP Cell Painting dataset. The pipeline performs image segmentation, contour extraction, dimensionality reduction via PCA, and clustering analysis to identify morphological patterns in cells under genetic perturbations.

## System Requirements

### Hardware
- **RAM:** Minimum 4GB
- **Storage:** At least 100GB free space (recommended: cloud storage)
- **GPU:** Not required

### Operating Systems
- Windows 11 (64-bit)
- Linux
- macOS

### Software Dependencies

Install the required Python packages:

```bash
pip install awscli pandas scikit-learn matplotlib pillow opencv-python dask scipy scikit-image
```

**Required packages:**
- `awscli` - Access cell images from AWS S3 Bucket
- `pandas` - Data manipulation
- `scikit-learn` - Machine learning algorithms
- `matplotlib` - Visualization
- `pillow` - Image processing
- `opencv-python` - Computer vision operations
- `dask` - Parallel computing
- `scipy` - Scientific computing
- `scikit-image` - Image processing

## Installation

1. **Clone this repository:**
```bash
git clone https://github.com/HarshilMBhojwani/unsupervised_cell_moprhology_analyzes.git
cd unsupervised_cell_moprhology_analyzes
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Dataset Access

### Downloading Cell Images

The images are stored in an AWS S3 bucket and will take approximately 4-6 hours to download.

1. **Create a directory for the dataset:**
```bash
mkdir /YOUR_DIRECTORY_PATH/CPJUMP1_dataset/
```

2. **Download images from AWS S3:**
```bash
aws s3 sync --no-sign-request \
  s3://cellpainting-gallery/cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/ \
  /YOUR_DIRECTORY_PATH/CPJUMP1_dataset/
```

3. **Clone the CPJUMP1 metadata repository:**
```bash
git clone https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1.git
```

### Pre-segmented Images (Optional)

If you have access to Northeastern University's Explorer Cluster, pre-segmented images are available at:
- Original images: `/projects/wan-lab/vampire/fig2_genes`
- Segmented images: `/projects/wan-lab/vampire/fig2_genes_segmented`

## Pipeline Structure

The analysis pipeline consists of 5 main Python scripts and 2 utility files:

### Main Scripts
1. **`segment.py`** - Image segmentation
2. **`data.py`** - Contour extraction and data preparation
3. **`normalize.py`** - Data normalization
4. **`pca.py`** - Principal Component Analysis
5. **`cluster.py`** - K-Means and hierarchical clustering with UMAP visualization

### Utility Files
- **`amath.py`** - Mathematical utility functions
- **`plots.py`** - Plotting utilities

## Usage

Follow these steps to replicate the analysis:

### Step 1: Image Segmentation (Optional)

**Skip this step if you already have segmented images.**

Edit the paths in `segment.py`:

```python
directory_path = '/YOUR_DIRECTORY_PATH/CPJUMP1_dataset/2020_11_04_CPJUMP1/images/'

plate_map = '/YOUR_DIRECTORY_PATH/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/platemaps/2020_11_04_CPJUMP1/platemap/JUMP-Target-1_crispr_platemap.txt'

meta_data = '/YOUR_DIRECTORY_PATH/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/external_metadata/JUMP-Target-1_crispr_metadata.tsv'

save_path = '/YOUR_DIRECTORY_PATH/fig2_genes/'

save_path_thresholded = '/YOUR_DIRECTORY_PATH/fig2_genes_segmented/'
```

Run:
```bash
python segment.py
```

### Step 2: Extract Contours

Edit the path in `data.py`:

```python
thresholded_image_path = '/YOUR_DIRECTORY_PATH/fig2_genes_segmented/'
```

Run:
```bash
python data.py
```

This extracts contours from segmented images and saves them as a pandas DataFrame in a pickle file.

### Step 3: Normalize Data

Run normalization on extracted contours:

```bash
python normalize.py
```

### Step 4: Principal Component Analysis

Perform PCA and calculate cumulative variance:

```bash
python pca.py
```

Results are saved as a pandas DataFrame in a pickle file.

### Step 5: Clustering Analysis

Perform K-Means and hierarchical clustering with UMAP visualization:

```bash
python cluster.py
```

This generates:
- UMAP plots showing cluster distributions
- Bar charts visualizing clustering results

## Output

The pipeline generates:
- Segmented cell images
- Extracted contour data (pickle files)
- Normalized feature matrices
- PCA results with variance analysis
- Clustering visualizations (UMAP plots and bar charts)

## Citation

If you use this code in your research, please cite the relevant papers and acknowledge the JUMP Cell Painting Consortium for the dataset.

## Acknowledgments

- JUMP Cell Painting Consortium for the dataset
- Northeastern University's Wan Lab for computational resources