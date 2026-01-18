import os
import arcpy

base_path = "D:\download2\mgisdata"
folders = ["Austin", "BlackHills", "Oregon", "Rapidcity", "Usa", "World"]

for folder in folders:
    folder_path = os.path.join(base_path, folder)
    print("\n=== found: {folder} ===")


    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith(('.tif', '.jpg', '.png', '.img', '.shp')):
                print("found: {os.path.join(root, file)}")