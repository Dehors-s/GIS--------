# coding=utf-8
# NWPU_YOLOv8_Service_Client.pyt
import arcpy as ARCPY
import os
import sys
import urllib2
import json
import base64
import tempfile
import numpy as np

######################### Globals ####################################

######################### General Functions ###########################

def isPro():
    """Return boolean indicating whether script is running in PRO
    """
    import os as OS
    arcInfo = ARCPY.GetInstallInfo()
    productName = arcInfo['ProductName'].upper()
    isPro = False
    if productName == "ARCGISPRO":
        isPro = True
    if productName == "SERVER":
        pathEnvPro = OS.path.join(arcInfo['InstallDir'], r"bin/Python/envs")
        if OS.path.isdir(pathEnvPro):
            isPro = True
    return isPro

def paramChanged(param, checkValue=False):
    changed = param.altered and not param.hasBeenValidated
    if checkValue:
        if param.value:
            return changed
        else:
            return False
    else:
        return changed

def getTextParameter(params, paramNum, fieldName=False):
    """Obtains "optional" Field Parameters.

    INPUTS:
    paramNum (int): parameter number

    RETURN (float/int, None): parameter value if set, None otherwise.
    """

    value = params[paramNum].valueAsText
    if fieldName:
        if value:
            value = value.upper()
    if value == "#" or value == "":
        value = None

    return value

def getNumericParameter(params, paramNum):
    """Obtains "optional" Float and Int parameters.

    INPUTS:
    paramNum (int): parameter number

    RETURN (float/int, None): parameter value if set, None otherwise.
    """

    value = params[paramNum].value
    if value == 0.0:
        strValue = params[paramNum].valueAsText
        if strValue == "#" or strValue == "":
            value = None

    return value

class Toolbox(object):
    def __init__(self):
        """Define the toolbox (the name of the toolbox is the name of the
        .pyt file)."""
        self.label = "NWPU VHR-10 Service Client"
        self.alias = "NWPUServiceClient"
        self.helpContext = 50

        #### List of tool classes associated with this toolbox ####
        self.tools = [NWPUServiceDetection]

class NWPUServiceDetection(object):
    """
    NWPU VHR-10 Service Detection. Call YOLOv8 model for object detection via HTTP service.
    METHOD:
        __init__(): Define tool name and class info
        getParameterInfo(): Define parameter definitions in tool
        isLicensed(): Set whether tool is licensed to execute
        updateParameters():Modify the values and properties of parameters
                           before internal validation is performed
        updateMessages(): Modify the messages created by internal validation
                          for each tool parameter.
        execute(): Runtime script for the tool
    """

    def __init__(self):
        """Define the tool (tool name is the name of the class)."""
        self.label = "NWPU VHR-10 Service Detection"
        self.description = "调用YOLOv8模型进行目标检测"
        self.canRunInBackground = False
        self.helpContext = 50000001

    def getParameterInfo(self):
        """Define parameter definitions"""
        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="输入遥感图像",
                                 name="input_raster",
                                 datatype="GPRasterLayer",
                                 parameterType="Required",
                                 direction="Input")

        param1 = ARCPY.Parameter(displayName="推理服务URL",
                                 name="service_url",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")
        param1.value = "http://localhost:5000/predict"

        param2 = ARCPY.Parameter(displayName="输出检测结果",
                                 name="output_features",
                                 datatype="DEFeatureClass",
                                 parameterType="Required",
                                 direction="Output")

        param3 = ARCPY.Parameter(displayName="置信度阈值",
                                 name="confidence_threshold",
                                 datatype="GPDouble",
                                 parameterType="Optional",
                                 direction="Input")
        param3.value = 0.25

        param4 = ARCPY.Parameter(displayName="IoU阈值",
                                 name="iou_threshold",
                                 datatype="GPDouble",
                                 parameterType="Optional",
                                 direction="Input")
        param4.value = 0.45

        #### Initialize Output Schema ####
        param2.parameterDependencies = [param0.name]
        param2.schema.featureTypeRule = "AsSpecified"
        param2.schema.featureType = "Simple"
        param2.schema.geometryTypeRule = "AsSpecified"
        param2.schema.geometryType = "Polygon"
        param2.schema.fieldsRule = "None"

        #### Add Fields ####
        addFields = []
        fieldNames = ["Class", "Confidence", "ClassID", "InferenceTime"]
        fieldTypes = ["TEXT", "FLOAT", "SHORT", "FLOAT"]
        
        for fieldInd, fieldName in enumerate(fieldNames):
            fieldType = fieldTypes[fieldInd]
            newField = ARCPY.Field()
            newField.name = fieldName
            newField.type = fieldType
            if fieldType == "TEXT":
                newField.length = 50
            addFields.append(newField)
        param2.schema.additionalFields = addFields

        params = [param0, param1, param2, param3, param4]
        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        try:
            input_raster = parameters[0].valueAsText
            service_url = parameters[1].valueAsText
            output_features = parameters[2].valueAsText
            conf_thres = getNumericParameter(parameters, 3)
            iou_thres = getNumericParameter(parameters, 4)

            ARCPY.AddMessage("开始 NWPU VHR-10 服务检测...")
            ARCPY.AddMessage("服务URL: {}".format(service_url))
            ARCPY.AddMessage("输入栅格: {}".format(input_raster))

            # 创建服务客户端
            client = YOLOv8ServiceClient(service_url, messages)

            # 处理栅格数据
            self.process_raster_with_service(input_raster, output_features, client, conf_thres, iou_thres, messages)

            ARCPY.AddMessage("检测完成! 结果保存至: {}".format(output_features))

        except Exception as e:
            ARCPY.AddError("执行过程中出错: {}".format(str(e)))
            import traceback
            ARCPY.AddError(traceback.format_exc())
            raise

    def process_raster_with_service(self, input_raster, output_features, client, conf_thres, iou_thres, messages):
        """使用服务处理栅格数据"""
        try:
            desc = ARCPY.Describe(input_raster)
            spatial_ref = desc.spatialReference
            extent = desc.extent
            cell_size_x = desc.meanCellWidth
            cell_size_y = desc.meanCellHeight

            ARCPY.AddMessage("空间参考: {}".format(spatial_ref.name))
            ARCPY.AddMessage("范围: {}".format(extent))

            # 创建输出要素类
            ARCPY.AddMessage("创建输出要素类...")
            ARCPY.CreateFeatureclass_management(
                out_path=os.path.dirname(output_features),
                out_name=os.path.basename(output_features),
                geometry_type="POLYGON",
                spatial_reference=spatial_ref
            )

            # 添加字段
            ARCPY.AddField_management(output_features, "Class", "TEXT", "", "", 50)
            ARCPY.AddField_management(output_features, "Confidence", "FLOAT")
            ARCPY.AddField_management(output_features, "ClassID", "SHORT")
            ARCPY.AddField_management(output_features, "InferenceTime", "FLOAT")

            # 读取栅格数据
            ARCPY.AddMessage("读取栅格数据...")
            raster_array = ARCPY.RasterToNumPyArray(input_raster)
            ARCPY.AddMessage("栅格数组形状: {}".format(raster_array.shape))

            # 处理图像格式
            if len(raster_array.shape) == 3:
                if raster_array.shape[0] in [3, 4]:
                    image = np.transpose(raster_array, (1, 2, 0))
                    if image.shape[2] > 3:
                        image = image[:, :, :3]
                else:
                    image = raster_array
            else:
                image = np.stack([raster_array] * 3, axis=2)

            # 确保数据类型为uint8
            if image.dtype != np.uint8:
                image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)

            ARCPY.AddMessage("处理后的图像形状: {}".format(image.shape))

            # 保存临时图像文件
            temp_dir = tempfile.gettempdir()
            temp_image_path = os.path.join(temp_dir, "temp_detection_image.jpg")

            # 使用PIL保存图像（兼容Python 2.7）
            import PIL.Image as Image
            pil_image = Image.fromarray(image)
            pil_image.save(temp_image_path)

            # 调用推理服务
            ARCPY.AddMessage("调用推理服务...")
            results = client.predict_image(temp_image_path, conf_thres, iou_thres)

            if not results:
                ARCPY.AddWarning("未检测到任何目标")
                return

            ARCPY.AddMessage("检测到 {} 个目标".format(len(results['results'])))
            ARCPY.AddMessage("推理时间: {:.3f}秒".format(results.get('inference_time', 0)))

            # 创建要素
            fields = ["SHAPE@", "Class", "Confidence", "ClassID", "InferenceTime"]
            with ARCPY.da.InsertCursor(output_features, fields) as cursor:
                for i, result in enumerate(results['results']):
                    bbox = result['bbox']
                    class_name = result['class_name']
                    confidence = result['confidence']
                    class_id = result['class_id']

                    # 计算地理坐标
                    xmin = extent.XMin + bbox[0] * cell_size_x
                    ymax = extent.YMax - bbox[1] * cell_size_y
                    xmax = extent.XMin + bbox[2] * cell_size_x
                    ymin = extent.YMax - bbox[3] * cell_size_y

                    # 创建多边形
                    array = ARCPY.Array([
                        ARCPY.Point(xmin, ymin),
                        ARCPY.Point(xmax, ymin),
                        ARCPY.Point(xmax, ymax),
                        ARCPY.Point(xmin, ymax),
                        ARCPY.Point(xmin, ymin)
                    ])
                    polygon = ARCPY.Polygon(array, spatial_ref)

                    # 插入要素
                    cursor.insertRow([polygon, class_name, confidence, class_id, results.get('inference_time', 0)])

                    if i < 10:  # 只显示前10个检测结果
                        ARCPY.AddMessage("检测到: {} (置信度: {:.3f})".format(class_name, confidence))

            ARCPY.AddMessage("成功创建 {} 个检测要素".format(len(results['results'])))

            # 清理临时文件（优化异常处理）
            try:
                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)
                    ARCPY.AddMessage("临时文件已清理: {}".format(temp_image_path))
            except OSError as e:
                ARCPY.AddWarning("临时文件清理失败: {}".format(str(e)))

        except Exception as e:
            ARCPY.AddError("处理栅格数据时出错: {}".format(str(e)))
            raise

class YOLOv8ServiceClient(object):
    """YOLOv8 服务客户端"""

    def __init__(self, service_url, messages=None):
        self.service_url = service_url
        self.messages = messages

    def log(self, message):
        """记录日志"""
        if self.messages:
            self.messages.AddMessage(message)
        else:
            print(message)

    def predict_image(self, image_path, conf_thres=0.25, iou_thres=0.45):
        """预测单张图像"""
        try:
            # 读取图像并编码为base64（关键修复：转为Unicode字符串）
            with open(image_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')  # 新增decode('utf-8')

            # 准备请求数据
            request_data = json.dumps({
                'image': image_data,
                'conf_thres': conf_thres,
                'iou_thres': iou_thres
            })

            # 发送请求
            req = urllib2.Request(self.service_url, request_data, {'Content-Type': 'application/json'})
            response = urllib2.urlopen(req)
            result = json.loads(response.read())

            if result.get('success'):
                self.log("推理成功: 检测到 {} 个目标".format(result.get('detections_count', 0)))
                return result
            else:
                self.log("推理失败: {}".format(result.get('error', 'Unknown error')))
                return None

        except Exception as e:
            self.log("调用服务失败: {}".format(str(e)))
            return None

    def health_check(self):
        """健康检查"""
        try:
            req = urllib2.Request(self.service_url.replace('/predict', '/health'))
            response = urllib2.urlopen(req)
            result = json.loads(response.read())
            return result.get('status') == 'healthy'
        except:
            return False

# 依赖检查
try:
    import numpy as np
except ImportError:
    ARCPY.AddError("请确保numpy已安装在ArcGIS Python环境中")

try:
    import PIL.Image as Image
except ImportError:
    ARCPY.AddError("请确保Pillow已安装在ArcGIS Python环境中")

# 使用示例代码
if __name__ == "__main__":
    # 测试服务客户端
    client = YOLOv8ServiceClient("http://localhost:5000/predict")

    # 健康检查
    if client.health_check():
        print("服务健康")
    else:
        print("服务不可用")