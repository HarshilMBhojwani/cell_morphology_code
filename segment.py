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
##################################### Extracts all the Crispr Perturbed Genes ######################################
####################################################################################################################
def extract_genes_from_plate(directory_path, plate_name,chanel_name):
    image_list = []
    for i in os.listdir(directory_path):

        if plate_name in i:

            print(f'Plate found = {i}')

            plate_path = os.path.join(directory_path, i, 'Images')
            
            for j in os.listdir(plate_path) :
                if chanel_name in j and (j.endswith('tiff') or j.endswith('tif')):
                    image_path = os.path.join(plate_path, j)
                    image_list.append(image_path)

        
        continue

    return image_list

####################################################################################################################
##################################### Saves the Crispr Perturbed Geneswise #########################################
####################################################################################################################
            
def store_images_gene_wise(plate_name, image_list,save_path = '/USER_DEFINED_PATH/fig2_genes/', platemap = '/USER_DEFINED_PATH/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/platemaps/2020_11_04_CPJUMP1/platemap/JUMP-Target-1_crispr_platemap.txt', metadata ='/USER_DEFINED_PATH/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/external_metadata/JUMP-Target-1_crispr_metadata.tsv'):
    
    plate_path=os.path.join(save_path, plate_name)
    os.makedirs(plate_path, exist_ok=True)
    rows=[0,'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P']
    well_position = []
    broad_sample = []
    negcon_index=0
    for i in image_list:
        gene = os.path.basename(i)
        gene_position = gene[:6]
        row = gene_position[1:3]
        row = int(row)
        well_position=rows[row]
        well_position=str(well_position)+str(gene_position[4:])

        database_well = pd.read_csv(platemap, delimiter='\t')
        subset_broad_sample = database_well.loc[database_well['well_position']==well_position, 'broad_sample']
        
        if subset_broad_sample.empty or pd.isna(subset_broad_sample.iloc[0]):
            broad_sample=None
        else:
            broad_sample=str(subset_broad_sample.iloc[0])
        

        if broad_sample !=None:
            database_gene = pd.read_csv(metadata, delimiter='\t')
            subset_gene = database_gene.loc[database_gene['broad_sample']==broad_sample, 'gene']
            
            if subset_gene.empty or pd.isna((subset_gene.iloc[0])):
                gene_name=None
            else:
                gene_name=str(subset_gene.iloc[0])
           
        
            subset_pert = database_gene.loc[database_gene['broad_sample']==broad_sample, 'pert_type']
            
            if subset_pert.empty or pd.isna((subset_pert.iloc[0])):
                pert_type=None
            else:
                pert_type=str(subset_pert.iloc[0])
                
    
            if pert_type == 'control' and gene_name == None:# control type is negcon
                
                gene_name = str(broad_sample + '_'+ 'negcon')
    
            elif pert_type == 'control' and gene_name != None :
                
                gene_name=str(broad_sample + '_' + 'poscon' +'_'+ gene_name)
    
            elif (pert_type=='trt'):
                gene_name = str(broad_sample + '_' +well_position+'_'+ gene_name)
    
            
           
            gene_save_path=os.path.join(plate_path, gene_name)
    
            os.makedirs(gene_save_path, exist_ok=True)
            shutil.copy(i, gene_save_path)

####################################################################################################################
##################################### Performs Binary Thresholdng on Every Image #########################################
####################################################################################################################
            
def image_thresholding(file_path, save_path):

    for plate in os.listdir(file_path):
        plate_path=os.path.join(file_path, plate)
        for gene in os.listdir(plate_path):
            gene_path=os.path.join(plate_path, gene)
            for images in os.listdir(gene_path):
                image_path = os.path.join(gene_path, images) 
                image_open = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

                
                _, thresholded_image = cv2.threshold(image_open, 20, 255, cv2.THRESH_BINARY)
                contours, _ =cv2.findContours(thresholded_image.astype('uint8'), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    if x==0 or (x+w)==thresholded_image.shape[1]or y==0 or (y+h)==thresholded_image.shape[0]:
                        thresholded_image[y:y+h, x:x+w]=0
                        
                
                thresholded_image_save_path=os.path.join(save_path, plate, gene)
                os.makedirs(thresholded_image_save_path, exist_ok=True)
                
                thresholded_image_name=os.path.join(thresholded_image_save_path, images)
                cv2.imwrite(thresholded_image_name,thresholded_image)
                print(f'Thresholded image saved')



def main():

    directory_path = '/ENTER YOUR DIRECTORY HERE/CPJUMP1_dataset/2020_11_04_CPJUMP1/images/'
    plate_map =  '/ENTER YOUR DIRECTORY HERE/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/platemaps/2020_11_04_CPJUMP1/platemap/JUMP-Target-1_crispr_platemap.txt'
    meta_data = '/ENTER YOUR DIRECTORY HERE/2024_Chandrasekaran_NatureMethods_CPJUMP1/metadata/external_metadata/JUMP-Target-1_crispr_metadata.tsv'
    save_path='/ENTER YOUR DIRECTORY HERE/fig2_genes/'
    save_path_thresholded = '/ENTER YOUR DIRECTORY HERE/fig2_genes_segmented/'
    plate_name_1 = 'BR00117000'
    plate_name_2 = 'BR00117003'
    plate_name_3 = 'BR00117004'
    plate_name_4 = 'BR00117005'
    chanel_name='ch5'

    image_list_1 = extract_genes_from_plate(directory_path, plate_name_1, chanel_name)
    image_list_2 = extract_genes_from_plate(directory_path, plate_name_2, chanel_name)
    image_list_3 = extract_genes_from_plate(directory_path, plate_name_3, chanel_name)
    image_list_4 = extract_genes_from_plate(directory_path, plate_name_4, chanel_name)

    #print(f'The length of image list is {len(image_list)}')

    store_images_gene_wise(plate_name_1 , image_list_1,save_path, plate_map,meta_data)
    store_images_gene_wise(plate_name_2 , image_list_2,save_path, plate_map,meta_data)
    store_images_gene_wise(plate_name_3 , image_list_3,save_path, plate_map,meta_data)
    store_images_gene_wise(plate_name_4 , image_list_4,save_path, plate_map,meta_data)
    
    image_thresholding(save_path, save_path_thresholded)

if name == '__main__':
    main()






