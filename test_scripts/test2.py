# coding=utf-8
# NWPU_YOLOv8_Service_Client.pyt
import arcpy
import os
import sys
import urllib2
import json
import base64
import tempfile
import numpy as np  # 提前导入numpy，避免使用时未定义


class Toolbox(object):
    def __init__(self):
        self.label = "NWPU VHR-10 Service Client"
        self.alias = "NWPUServiceClient"
        self.tools = [NWPUServiceDetection]


class NWPUServiceDetection(object):
    def __init__(self):
        self.label = "NWPU VHR-10 Service Detection"
        self.description = "通过HTTP服务调用YOLOv8模型进行目标检测"
        self.canRunInBackground = False

    def getParameterInfo(self):
        params = []

        # 输入栅格
        params.append(arcpy.Parameter(
            name="input_raster",
            displayName="输入遥感图像",
            direction="Input",
            datatype="GPRasterLayer",
            parameterType="Required"
        ))

        # 服务URL
        params.append(arcpy.Parameter(
            name="service_url",
            displayName="推理服务URL",
            direction="Input",
            datatype="GPString",
            parameterType="Required"
        ))
        params[1].value = "http://localhost:5000/predict"

        # 输出要素类
        params.append(arcpy.Parameter(
            name="output_features",
            displayName="输出检测结果",
            direction="Output",
            datatype="DEFeatureClass",
            parameterType="Required"
        ))

        # 置信度阈值
        params.append(arcpy.Parameter(
            name="confidence_threshold",
            displayName="置信度阈值",
            direction="Input",
            datatype="GPDouble",
            parameterType="Optional"
        ))
        params[3].value = 0.25

        # IoU阈值
        params.append(arcpy.Parameter(
            name="iou_threshold",
            displayName="IoU阈值",
            direction="Input",
            datatype="GPDouble",
            parameterType="Optional"
        ))
        params[4].value = 0.45

        return params

    def execute(self, parameters, messages):
        try:
            input_raster = parameters[0].valueAsText
            service_url = parameters[1].valueAsText
            output_features = parameters[2].valueAsText
            conf_thres = parameters[3].value
            iou_thres = parameters[4].value

            arcpy.AddMessage("开始 NWPU VHR-10 服务检测...")
            arcpy.AddMessage("服务URL: {}".format(service_url))
            arcpy.AddMessage("输入栅格: {}".format(input_raster))

            # 创建服务客户端
            client = YOLOv8ServiceClient(service_url, messages)

            # 处理栅格数据
            self.process_raster_with_service(input_raster, output_features, client, conf_thres, iou_thres, messages)

            arcpy.AddMessage("检测完成! 结果保存至: {}".format(output_features))

        except Exception as e:
            arcpy.AddError("执行过程中出错: {}".format(str(e)))
            import traceback
            arcpy.AddError(traceback.format_exc())
            raise

    def process_raster_with_service(self, input_raster, output_features, client, conf_thres, iou_thres, messages):
        """使用服务处理栅格数据"""
        try:
            desc = arcpy.Describe(input_raster)
            spatial_ref = desc.spatialReference
            extent = desc.extent
            cell_size_x = desc.meanCellWidth
            cell_size_y = desc.meanCellHeight

            arcpy.AddMessage("空间参考: {}".format(spatial_ref.name))
            arcpy.AddMessage("范围: {}".format(extent))

            # 创建输出要素类
            arcpy.AddMessage("创建输出要素类...")
            arcpy.CreateFeatureclass_management(
                out_path=os.path.dirname(output_features),
                out_name=os.path.basename(output_features),
                geometry_type="POLYGON",
                spatial_reference=spatial_ref
            )

            # 添加字段
            arcpy.AddField_management(output_features, "Class", "TEXT", "", "", 50)
            arcpy.AddField_management(output_features, "Confidence", "FLOAT")
            arcpy.AddField_management(output_features, "ClassID", "SHORT")
            arcpy.AddField_management(output_features, "InferenceTime", "FLOAT")

            # 读取栅格数据
            arcpy.AddMessage("读取栅格数据...")
            raster_array = arcpy.RasterToNumPyArray(input_raster)
            arcpy.AddMessage("栅格数组形状: {}".format(raster_array.shape))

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

            arcpy.AddMessage("处理后的图像形状: {}".format(image.shape))

            # 保存临时图像文件
            temp_dir = tempfile.gettempdir()
            temp_image_path = os.path.join(temp_dir, "temp_detection_image.jpg")

            # 使用PIL保存图像（兼容Python 2.7）
            import PIL.Image as Image
            pil_image = Image.fromarray(image)
            pil_image.save(temp_image_path)

            # 调用推理服务
            arcpy.AddMessage("调用推理服务...")
            results = client.predict_image(temp_image_path, conf_thres, iou_thres)

            if not results:
                arcpy.AddWarning("未检测到任何目标")
                return

            arcpy.AddMessage("检测到 {} 个目标".format(len(results['results'])))
            arcpy.AddMessage("推理时间: {:.3f}秒".format(results.get('inference_time', 0)))

            # 创建要素
            fields = ["SHAPE@", "Class", "Confidence", "ClassID", "InferenceTime"]
            with arcpy.da.InsertCursor(output_features, fields) as cursor:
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
                    array = arcpy.Array([
                        arcpy.Point(xmin, ymin),
                        arcpy.Point(xmax, ymin),
                        arcpy.Point(xmax, ymax),
                        arcpy.Point(xmin, ymax),
                        arcpy.Point(xmin, ymin)
                    ])
                    polygon = arcpy.Polygon(array, spatial_ref)

                    # 插入要素
                    cursor.insertRow([polygon, class_name, confidence, class_id, results.get('inference_time', 0)])

                    if i < 10:  # 只显示前10个检测结果
                        arcpy.AddMessage("检测到: {} (置信度: {:.3f})".format(class_name, confidence))

            arcpy.AddMessage("成功创建 {} 个检测要素".format(len(results['results'])))

            # 清理临时文件（优化异常处理）
            try:
                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)
                    arcpy.AddMessage("临时文件已清理: {}".format(temp_image_path))
            except OSError as e:
                arcpy.AddWarning("临时文件清理失败: {}".format(str(e)))

        except Exception as e:
            arcpy.AddError("处理栅格数据时出错: {}".format(str(e)))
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
    arcpy.AddError("请确保numpy已安装在ArcGIS Python环境中")

try:
    import PIL.Image as Image
except ImportError:
    arcpy.AddError("请确保Pillow已安装在ArcGIS Python环境中")

# 使用示例代码
if __name__ == "__main__":
    # 测试服务客户端
    client = YOLOv8ServiceClient("http://localhost:5000/predict")

    # 健康检查
    if client.health_check():
        print("服务健康")
    else:
        print("服务不可用")