import pandas as pd
import os
import shutil
import sys
import tifffile as tiff
import cv2
import pickle
import numpy as np
from amath import *
import matplotlib.pyplot as plt
from scipy import cluster, spatial, interpolate
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm

def cluster_contours(pc, name, n_clusters=5, n_pcs=20, random_state=None):
    '''
    K_means clustering of contour principal components.

    Parameters
    ----------
    pc:ndarray
        Principal components of contours.
    n_clusters: int, optional
        Numner of cluster
    n_pcs:int, optinal
     Number of principal components used for approximation
    random_state : None of int, optional
        Random state for K-means clustering.
    Returns
    ------------
    cluster_id_df : DataFrame
        DataFrame of objects cluster id and min distance to centroid

    Returns
    -------------
    cluster_id_df :DataFrame
        DataFrame of objects cluster id and min distance to centroid
    centroids : ndarray
            Coordinates of cluster centrs of K-mean clusters.
    intertia : float
        Sum of squared distacnes of samples to their closest cluster center
    '''
    pc_truncated = pc[:, :n_pcs]
    pc_truncated_normalized = preprocessing.normalize(pc_truncated)
    #k-means clustering of normalized principal coordinates
    k_means = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        init='k-means++',
        n_init=3,
        max_iter=300
    ).fit(pc_truncated_normalized)
    #s_score=silhouette_score(pc_truncated_normalized, k_means.labels_)
    centroids = k_means.cluster_centers_
    inertia = k_means.inertia_
    distance = spatial.distance.cdist(pc_truncated_normalized, centroids)
    cluster_id = np.argmin(distance, axis=1)
    min_distance = np.min(distance, axis=1)

    # tag each object with cluster id
    cluster_id_df = pd.DataFrame({
        'name': name,
        'cluster_id': cluster_id,
        'distance_to_centroid': min_distance
    })
    return cluster_id_df, centroids, inertia
    
def get_labeled_contours_df(contours, cluster_id_df):
    '''
    Return contour coordinates, clusterid, and distance to centroid.

    Parameters
    ------------------
    contours: ndarray
        Object contours, with shape (n_contours, 2*n_points).
    cluster_id_df:DataFrame
        Dataframe of objects cluster id and min distance to centroid
    Returns
    -----------------
     labeled_contours_df : DaraFrame
        DataFrame of contour coordinates, cluster id, and min
        distance to centroid.

    '''
    contours_df = pd.DataFrame({'contour': contours})
    return contours_df.join(cluster_id_df)

def get_mean_cluster_contours(labeled_contours_df):
    '''
    Return mean contour of each cluster.
    Parameters
    ----------------------
    labeled_contours_df: DataFrame
        DataFrame of contour coordinates, cluster id, and min distance to centroid.

    Returns
    --------------------
    mean_cluster_contours: ndarray
        Mean contour of each cluster
    '''
    df = pd.read_pickle(labeled_contours_df)
    df_grouped=df.groupby('cluster_id')
    mean_list=[]
    for cluster_id, group in df_grouped:
        mean=np.mean(group['contour'].tolist(), axis=0)
        mean_list.append(mean)
    return np.array(mean_list)
    #return df.drop(['distance_to_centroid','name'], axis=1).groupby('cluster_id').mean().values

def count_genes_each_cluster(labeled_contours_df):

    df = pd.read_pickle(labeled_contours_df)
    cluster_name = {}
    for cluster_id in df['cluster_id'].unique():
        cluster_data = df[df['cluster_id']==cluster_id]
        name_counts = cluster_data['name'].value_counts().to_dict()
        cluster_name[cluster_id]=name_counts
    return cluster_name

def hierarchical_cluster_contour(labeled_contours_df):
    '''
    Compute data structrue for rendering dendogram.

    Parameters
    ----------------------------
    labeled_contours_df:DataFrame
        DataFrame of contour coordinaes, cluster id, and min
        distance to centroid
    Returns
    --------------------
    pair_distance: ndarray
        Pairwise distance of mean cluster contour.
        result of scipy.spatial.distance.pdist.
    Linkage_matrix: ndarray
        Linkage matrix of dendogram.
        Result of scipy,cluster.hierarchy.linkage
    branches: dict
        A dictionary of data structures computed to render the dendrogram.
        Result of scipy,cluster.hierarchy.dendogram
    '''
    cluster_name_dict = count_genes_each_cluster(labeled_contours_df)
    mean_cluster_contours = get_mean_cluster_contours(labeled_contours_df)
    pair_distance=spatial.distance.pdist(mean_cluster_contours,'euclidean')
    linkage_matrix = cluster.hierarchy.linkage(pair_distance, method='ward')
    branches = cluster.hierarchy.dendrogram(
        linkage_matrix,
        p=10,
        truncate_mode='lastp',
        orientation='bottom',
        above_threshold_color='k'    
    )
    plt.close()
    return cluster_name_dict,pair_distance, linkage_matrix, branches, mean_cluster_contours


def plot_dendrogram_with_shapes(linkage_matrix, mean_cluster_contours, scale=3.0):
    fig, (ax_dendro, ax_shapes) = plt.subplots(2, 1, figsize=(16, 10), 
                                                gridspec_kw={'height_ratios': [4, 1.5], 'hspace': 0.05})
    
    dend = dendrogram(linkage_matrix, ax=ax_dendro, orientation='top', no_labels=False,
                      leaf_font_size=14)  # Added labels and increased font size
    ax_dendro.set_ylabel('Distance', fontsize=12)
    ax_dendro.set_title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
    ax_dendro.set_xticklabels([])  # Hide the default numeric labels
    
    # Get leaf positions and labels
    leaf_labels = dend['leaves']
    
    # Get x-positions directly from dendrogram
    # For n leaves, the x-positions are evenly spaced: 5, 15, 25, ...
    # scipy uses spacing of 10 between leaves
    leaf_x_positions = [5 + 10 * i for i in range(len(leaf_labels))]
    
    # Setup shapes axis
    ax_shapes.set_xlim(ax_dendro.get_xlim())
    ax_shapes.axis('off')
    
    # Calculate y-limits based on contours
    all_y_coords = []
    for contour in mean_cluster_contours:
        # Contour is flat: [x1, x2, ..., xN, y1, y2, ..., yN]
        n_points = len(contour) // 2
        all_y_coords.extend(contour[n_points:])  # Second half is y-coordinates
    
    if len(all_y_coords) > 0:
        y_range = max(all_y_coords) - min(all_y_coords)
        ax_shapes.set_ylim(-y_range * scale * 1.2, y_range * scale * 1.2)
    
    # Place contours at leaf positions
    for i, leaf_idx in enumerate(leaf_labels):
        x_pos = leaf_x_positions[i]
        
        # Get contour for this leaf (flat array)
        contour_flat = mean_cluster_contours[leaf_idx].copy()
        
        # Reshape from flat [x1,...,xN, y1,...,yN] to (N, 2)
        n_points = len(contour_flat) // 2
        contour_x = contour_flat[:n_points]
        contour_y = contour_flat[n_points:]
        contour = np.column_stack([contour_x, contour_y])
        
        # Center the contour
        centroid = contour.mean(axis=0)
        contour_centered = contour - centroid
        
        # Scale the contour
        contour_scaled = contour_centered * scale  # Fixed: added this line
        
        # Position at leaf x-coordinate
        contour_scaled[:, 0] += x_pos
        
        # Create and add polygon
        polygon = Polygon(contour_scaled, closed=True, 
                         edgecolor='darkblue', facecolor='lightblue',  # Fixed: edgecolour, alpha-
                         alpha=0.7, linewidth=1.5)  # Fixed: linwidth
        ax_shapes.add_patch(polygon)  # Fixed: was ax_shapes=add_patch
        
        # Add vertex points
        ax_shapes.plot(contour_scaled[:, 0], contour_scaled[:, 1], 
                      'o', color='darkred', markersize=3)
        
        # Add cluster label below shape
        ax_shapes.text(x_pos, -y_range * scale * 0.7, f'C{leaf_idx}',
                      ha='center', va='top', fontsize=12, fontweight='bold')
    plt.savefig(f'./plots/dendrogram_{len(mean_cluster_contours)}.png')
    plt.tight_layout()
    return fig, ax_dendro, ax_shapes, leaf_labels

def plot_stacked_bar(cluster_id_database):
    db = pd.read_pickle(cluster_id_database)
    # UNIQUE GROUPS
    clusters = db['cluster_id'].unique()
    names = db['name'].unique()
    # COUNT TABLE (matrix of counts)
    cluster_counts = []
    for c in clusters:
        dbc = db[db['cluster_id'] == c]
        name_counts = []
        for n in names:
            count = (dbc['name'] == n).sum()
            name_counts.append(count)
        cluster_counts.append(name_counts)
    cluster_counts = pd.DataFrame(cluster_counts, columns=names, index=clusters)
    cluster_counts = cluster_counts.sort_index()
    print(cluster_counts.head())
    # === PLOT STACKED BAR ===
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(cluster_counts))  # Keep this initialization
    
    for name in names:
        ax.bar(cluster_counts.index,
               cluster_counts[name],
               bottom=bottom,
               label=name)
        for i, value in enumerate(cluster_counts[name]):
            ax.text(x=i,
                   y=(bottom[i] + value/2),
                   s=str(value),
                   ha='center',
                   va='center',
                   fontsize=8,
                   color='white')
        # Remove the if/else and just update bottom
        bottom += cluster_counts[name]
        
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Count")
    ax.set_title("Stacked Bar Chart of Names per Cluster")
    ax.legend(title="Name")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'./plots/bar_chart_{len(clusters)}.png')
    plt.show()

def plot_umap(db_file):
    db = pd.read_pickle(db_file)
    print(db.head())
    contour = db['contour'].tolist()
    name = list(db['name'])
    
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    embeddings = reducer.fit_transform(contour)
    print(f'The shape of umap coordinates is {embeddings.shape}')
    
    # Add embeddings to dataframe
    db['umap_embeddings'] = embeddings.tolist()
    
    # Get unique gene names
    unique_genes = np.unique(name)
    n_genes = len(unique_genes)
    
    # Calculate grid dimensions (roughly square)
    n_cols = int(np.ceil(np.sqrt(n_genes)))
    n_rows = int(np.ceil(n_genes / n_cols))
    
    # Create large figure with subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten() if n_genes > 1 else [axes]  # Handle single subplot case
    
    for idx, names in enumerate(unique_genes):
        ax = axes[idx]
        
        # Filter data for this gene
        name_db = db[db['name'] == names]
        unique_cluster = name_db['cluster_id'].unique()
        
        # Assign colors for clusters
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_cluster)))
        color_map = dict(zip(unique_cluster, colors))
        print(f"{names}: {color_map}")
        
        # Plot each cluster separately for legend
        for cluster in unique_cluster:
            mask = name_db['cluster_id'] == cluster
            cluster_embeddings = np.array(name_db[mask]['umap_embeddings'].tolist())
            
            ax.scatter(cluster_embeddings[:, 0], cluster_embeddings[:, 1], 
                      marker='o', c=[color_map[cluster]], label=cluster, 
                      alpha=0.7, s=5, edgecolors='none')
        
        ax.set_xlabel('UMAP_X', fontsize=10)
        ax.set_ylabel('UMAP_Y', fontsize=10)
        ax.set_title(f'{names} ({len(unique_cluster)} clusters)', fontsize=11)
        ax.legend(title='Cluster', fontsize=8, title_fontsize=9, loc='best')
    
    # Hide any unused subplots
    for idx in range(n_genes, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'./plots/all_genes_umap_{len(unique_cluster)}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save updated dataframe
    db.to_pickle(db_file)  # Fixed: correct pandas method
    
    return db

def main():
inertia_list = []
file_path=  './negcon_selected_aligned_contours_pkl'
gene_data_frame = pd.read_pickle(file_path)
name = gene_data_frame['name']
for i in range(3, 17):
    
    df, centroid, inertia=cluster_contours(principal_components, name, n_clusters=i, n_pcs=19, random_state=2)
    inertia_list.append(inertia)
    #if i==11:
#   df.to_csv('./sample_kmeans_database_combined.csv', index=False)        
fig, ax = plt.subplots()
ax.plot(range(3, 17), inertia_list, 'bo-')
ax.set_xlabel('K_value')
ax.set_ylabel('inertia_score')
ax.set_title('Elbow Plot') 
ax.grid(True, alpha=0.4)
plt.savefig('./plots/K_means_elbow_combined_negcon')
plt.show()

os.makedirs('cluster_id_database_negcon', exist_ok=True)
aligned_samples_list=list(aligned_samples)
name = list(gene_data_frame['name'])
print(aligned_samples.shape)
for i in range(5, 16, 1):
    df, centroid, inertia=cluster_contours(principal_components, name, n_clusters=i, n_pcs=20, random_state=2)
    combined_df = get_labeled_contours_df(aligned_samples_list, df)

    combined_df = combined_df.iloc[:,[1,0,2,3]]
   
    combined_df.to_pickle(f'./cluster_id_database_negcon/{i}_cluster_database.pkl')

cluster_name_dict10,pair_distance10, linkage_matrix10, branches10, mean_10=hierarchical_cluster_contour('./cluster_id_database_negcon/10_cluster_database.pkl')
cluster_name_dict5,pair_distance5, linkage_matrix5, branches5, mean_5=hierarchical_cluster_contour('./cluster_id_database_negcon/5_cluster_database.pkl')
cluster_name_dict15,pair_distance15, linkage_matrix15, branches15, mean_15=hierarchical_cluster_contour('./cluster_id_database_negcon/15_cluster_database.pkl')

plot_stacked_bar('./cluster_id_database_negcon/10_cluster_database.pkl')
plot_stacked_bar('./cluster_id_database_negcon/5_cluster_database.pkl')
plot_stacked_bar('./cluster_id_database_negcon/15_cluster_database.pkl')

fig10, ax_dendro10, ax_shapes10, leaf_labels10 = plot_dendrogram_with_shapes(linkage_matrix10, mean_10, scale=1.0)
fig5, ax_dendro5, ax_shapes5, leaf_labels5 = plot_dendrogram_with_shapes(linkage_matrix5, mean_5, scale=1.0)
fig15, ax_dendro15, ax_shapes15, leaf_labels15 = plot_dendrogram_with_shapes(linkage_matrix15, mean_15, scale=1.0)

db = plot_umap('./cluster_id_database_negcon/5_cluster_database.pkl')
db = plot_umap('./cluster_id_database_negcon/10_cluster_database.pkl')
db = plot_umap('./cluster_id_database_negcon/15_cluster_database.pkl')

if __name__=="__main__":
    main()