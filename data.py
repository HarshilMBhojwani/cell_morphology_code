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




####################################################################################################################
##################################### Extracts Contours of those Binary Thresolded image and saves them#############
##################################### Saves them in a Panda datafram as a pkl file #################################
 ####################################################################################################################

def extracting_contour_from_gene(image_directory):
    gene_contour_list = []
    for i, image in emumerate(os.listdir(image_directory)):
        image_file=os.path.join(image_directory, image)
        object_img=cv2.imread(image_file, cv2.IMREAD_GRAYSCALE)
        contours,_=cv2.findContours(object_img.astype('uint8'), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if len(contours)==0:
            #return np.nan
            continue
        for contour in contours:
           
            contour = contour.reshape(-1,2).T
            contour=np.flip(contour, axis=1)
            if contour.size>=6:
                gene_contour_list.append(contour)

    return gene_contour_list
                
####################################################################################################################
## Please only change the intial directory name as per your use rest other details from the main folder are the same#
###################################################################################################################
def main():

    
    
    thresholded_image_path = '/ENTER YOUR DIRECTORY HERE/fig2_genes_segmented/'
    extract_contour_from_img_set(thresholded_image_path)

if __name__=="__main__":
    main()

