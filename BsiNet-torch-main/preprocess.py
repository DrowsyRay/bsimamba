## Example: A simple example to obtain distsance map and boundary map
import numpy as np
import os
import cv2
from osgeo import gdal
import scipy.ndimage as sn

def read_img(filename):
    dataset=gdal.Open(filename)

    im_width = dataset.RasterXSize
    im_height = dataset.RasterYSize

    im_geotrans = dataset.GetGeoTransform()
    im_proj = dataset.GetProjection()
    im_data = dataset.ReadAsArray(0,0,im_width,im_height)

    del dataset
    return im_proj, im_geotrans, im_width, im_height, im_data


def write_img(filename, im_proj, im_geotrans, im_data):
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    else:
        im_bands, (im_height, im_width) = 1,im_data.shape

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)

    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)

    if im_bands == 1:
        dataset.GetRasterBand(1).WriteArray(im_data)
    else:
        for i in range(im_bands):
            dataset.GetRasterBand(i+1).WriteArray(im_data[i])

    del dataset



maskRoot = r"C:\SWPU\Code-download\BsiNet-torch-main\BsiNet-torch-main\train\mask"
distRoot = r"C:\SWPU\Code-download\BsiNet-torch-main\BsiNet-torch-main\train\dist_contour_tif"
boundaryRoot = r"C:\SWPU\Code-download\BsiNet-torch-main\BsiNet-torch-main\train\test_preprocess"

for imgPath in os.listdir(maskRoot):
    input_path = os.path.join(maskRoot, imgPath)
    boundaryOutPath = os.path.join(boundaryRoot, imgPath)
    distOutPath = os.path.join(distRoot, imgPath)
    im_proj, im_geotrans, im_width, im_height, im_data = read_img(input_path)

    # # ========== 检测数据类型 ==========
    # print(f"当前mask文件 {imgPath} 的数据类型：{im_data.dtype}")
    # print(f"当前mask的像素值范围：{np.min(im_data)} ~ {np.max(im_data)}")

    # 部分输出：当前mask文件 234.tif 的数据类型：uint8
    #     当前mask的像素值范围：0 ~ 1

    # 说明:数据类型确实是 uint8（不是类型问题），但uint8 格式下的像素值范围仅 0~1，才是导致 Canny 检测不到边缘的真正核心问题
    #  简单说：✅ 数据类型没问题（是 uint8）；❌ 像素值范围问题（0~1 的 uint8，依然不满足 Canny 的检测要求）。

    result = cv2.distanceTransform(src=im_data, distanceType=cv2.DIST_L2, maskSize=3)
    min_value = np.min(result)
    max_value = np.max(result)
    scaled_image = ((result - min_value) / (max_value - min_value)) * 255
    result = scaled_image.astype(np.uint8)
    # result = result.astype(np.uint8)
    write_img(distOutPath, im_proj, im_geotrans, result)
    ##distance map(you can also use bwdist function in Matlab to obtain distance map)
    ###boundary(you can also use bwperim function in Matlab to obtain boundary map)
    boundary = cv2.Canny(im_data, 100, 200)
    ## dilation
    # kernel = np.ones((3, 3), np.uint8)
    # boundary = cv2.dilate(boundary, kernel, iterations=1)
    write_img(boundaryOutPath, im_proj, im_geotrans, boundary)







