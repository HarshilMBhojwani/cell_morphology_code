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


def get_explained_variance_ratio(explained_variance):
    explained_variance_ratio = explained_variance/np.sum(explained_variance,axis = -1, keepdims=True)
    return explained_variance_ratio

def get_cum_explained_variance_ratio(explained_variance_ratio):
    cum_explained_variance_ratio = np.cumsum(explained_variance_ratio, axis=-1)
    return cum_explained_variance_ratio

def get_optimal_n_pcs(cum_explained_variance_ratio, ratio=0.95):
        n_pcs = np.sum(cum_explained_variance_ratio<ratio, axis=-1)+1# add 1 to exceed the ratio
       
        max_pcs = cum_explained_variance_ratio.shape[-1]
        n_pcs = np.minimum(n_pcs, max_pcs)
    
        return n_pcs


def plot_pcs(pc, n_pcs=20):

    pc_whole=pc
    pc_whole_normalized = preprocessing.normalize(pc_whole)
    pc_truncated = pc[:, :n_pcs]

    pc_truncated_normalized = preprocessing.normalize(pc_truncated)

    plot_no=np.random.randint(0, pc_truncated.shape[0])

    selected_whole_element = pc_whole[plot_no]
    selected_truncated_element = pc_whole[plot_no]
    fig, ax = plt.subplots(figsize=(10,10))
    ax.scatter(selected_truncated_element[0], selected_truncated_element[1], marker = 'o', c='red')
    ax.plot(selected_whole_element[0], selected_whole_element[1], c='green', linstyle = '-')
    ax.set_xlabel('X_axis')
    ax.set_ylabel('Y_axis')

    return None


def main():

    file_path=  './negcon_selected_aligned_contours_pkl'
    gene_data_frame = pd.read_pickle(file_path)
    aligned_samples = gene_data_frame['contour']
    aligned_samples = np.array(aligned_samples.tolist()) 
   
    principal_direction, principal_components, explained_variance, mean_center = pca(aligned_samples, 'eig')

    gene_data_frame['pcs'] =principal_components.tolist()
    gene_data_frame['mean_contour']=[mean_center]*gene_data_frame.shape[0]
   
    gene_data_frame.to_pickle('./negcon_selected_aligned_contours_pkl')
    explained_variance_ratio = get_explained_variance_ratio(explained_variance)
    cum_explained_variance_ratio = get_cum_explained_variance_ratio(explained_variance_ratio)

    n_pcs = get_optimal_n_pcs(cum_explained_variance_ratio)
    np.savez('./negcon_selected_pca_results.npz',principal_directions=principal_direction,explained_variance=explained_variance, 
            explained_variance_ratio=explained_variance_ratio, 
            cum_explained_variance_ratio=cum_explained_variance_ratio,
                n_pcs=n_pcs)

    random = gene_data_frame.sample(n=1)
    contour = random['contour'].values[0]
    contour_x=contour[:50]
    contour_y = contour[50:]
    
    pc = random['pcs'].values[0]
    mean= random['mean_contour'].values[0]
    mean_x= mean[:50]
    mean_y=mean[50:]
   
   
    reconstructed_contour = np.dot(pc[:20],principal_direction.T[:20,:])+mean
    
    
    reconstructed_x=reconstructed_contour[:50]
    reconstructed_y=reconstructed_contour[50:]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(reconstructed_x, reconstructed_y, c='blue', label='Reconstructed' )
    ax1.scatter(contour_x, contour_y, c='r', label = 'Original')
    ax1.set_xlabel('X-Axis')
    ax1.set_ylabel('Y-Axis')
    #ax1.set_title('')
    ax1.grid(False)
    leg = ax1.legend(loc='upper left')
    plt.savefig('./plots/reduced_contour_plot')
    plt.show()



if __name__=="__main__":
    main()