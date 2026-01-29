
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

if sys.version_info[0] < 3:
    reload(sys)
    sys.setdefaultencoding('utf-8')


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
        self.tools = [NWPUServiceDetection, NWPURasterDetection]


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
        self.description = "Object detection using YOLOv8 model via HTTP service"
        self.canRunInBackground = False
        self.helpContext = 50000001

    def safeAddMessage(self, message):
        """Safely add message with Unicode handling for Python 2.7"""
        try:

            if isinstance(message, unicode):
                message = message.encode('utf-8')
            elif not isinstance(message, str):
                message = str(message)
            ARCPY.AddMessage(message)
        except Exception as e:

            try:
                ARCPY.AddMessage(str(message))
            except:
                ARCPY.AddMessage("Message contains non-ASCII characters")

    def safeAddError(self, message):
        """Safely add error message with Unicode handling for Python 2.7"""
        try:

            if isinstance(message, unicode):
                message = message.encode('utf-8')
            elif not isinstance(message, str):
                message = str(message)
            ARCPY.AddError(message)
        except Exception as e:

            try:
                ARCPY.AddError(str(message))
            except:
                ARCPY.AddError("Error message contains non-ASCII characters")

    def getParameterInfo(self):
        """Define parameter definitions"""
        #### Define Parameters ####
        param0 = ARCPY.Parameter(
            displayName="Input Raster Image",
            name="input_raster",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input"
        )

        param1 = ARCPY.Parameter(
            displayName="Service URL",
            name="service_url",
            datatype="GPString",
            parameterType="Required",
            direction="Input"
        )
        param1.value = "http://localhost:5000/predict"

        param2 = ARCPY.Parameter(
            displayName="Output Features",
            name="output_features",
            datatype="DEFeatureClass",
            parameterType="Required",
            direction="Output"
        )

        param3 = ARCPY.Parameter(
            displayName="Confidence Threshold",
            name="confidence_threshold",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        param3.value = 0.25

        param4 = ARCPY.Parameter(
            displayName="IoU Threshold",
            name="iou_threshold",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        param4.value = 0.45

        param5 = ARCPY.Parameter(
            displayName="Output Annotated Image (Optional)",
            name="output_annotated",
            datatype="DEFile",
            parameterType="Optional",
            direction="Output"
        )

        #### Initialize Output Schema ####
        param2.parameterDependencies = [param0.name]
        param2.schema.featureTypeRule = "AsSpecified"
        param2.schema.featureType = "Simple"
        param2.schema.geometryTypeRule = "AsSpecified"
        param2.schema.geometryType = "Polygon"
        param2.schema.fieldsRule = "None"

        #### Add Fields ####
        addFields = []
        fieldNames = ["Class", "Conf", "ClassID", "InfTime"]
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

        params = [param0, param1, param2, param3, param4, param5]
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

            output_annotated = None
            if parameters[5].value:
                output_annotated = parameters[5].valueAsText

                if output_annotated and not os.path.splitext(output_annotated)[1]:
                    input_ext = os.path.splitext(input_raster)[1].lower()
                    if input_ext in ['.tif', '.tiff']:
                        output_annotated += '.tif'
                    else:
                        output_annotated += '.jpg'

            self.safeAddMessage("Starting NWPU VHR-10 Service Detection...")
            self.safeAddMessage("Service URL: {0}".format(service_url))
            self.safeAddMessage("Input Raster: {0}".format(input_raster))
            if output_annotated:
                self.safeAddMessage("Output Annotated Image: {0}".format(output_annotated))

            # Create service client
            client = YOLOv8ServiceClient(service_url, self)

            # Process raster data with service
            self.process_raster_with_service(input_raster, output_features, client, conf_thres, iou_thres,
                                             output_annotated)

            self.safeAddMessage("Detection completed! Results saved to: {0}".format(output_features))
            if output_annotated:
                self.safeAddMessage("Annotated image saved to: {0}".format(output_annotated))

        except Exception as e:
            self.safeAddError("Error during execution: {0}".format(str(e)))
            import traceback
            self.safeAddError(traceback.format_exc())
            raise

    def process_raster_with_service(self, input_raster, output_features, client, conf_thres, iou_thres,
                                    output_annotated):
        """Process raster data using service - Fixed coordinate transformation issue"""
        try:
            self.safeAddMessage("Processing image file...")

            if hasattr(input_raster, 'value'):
                image_path = input_raster.value
            else:
                image_path = input_raster

            self.safeAddMessage("Image path: {0}".format(image_path))

            # Get raster spatial reference and geotransform information
            raster = ARCPY.Raster(input_raster)
            spatial_ref = raster.spatialReference
            raster_extent = raster.extent
            
            self.safeAddMessage("=== Raster Geographic Information ===")
            self.safeAddMessage("Raster extent: {0}".format(raster_extent))
            self.safeAddMessage("Raster width: {0}, height: {1}".format(raster.width, raster.height))
            self.safeAddMessage("Raster spatial reference: {0}".format(spatial_ref.name))
            
            # Calculate pixel to geographic coordinate transformation parameters
            cell_width = (raster_extent.XMax - raster_extent.XMin) / raster.width
            cell_height = (raster_extent.YMax - raster_extent.YMin) / raster.height
            
            self.safeAddMessage("Cell size: {0} x {1}".format(cell_width, cell_height))

            # Create feature class using raster spatial reference
            self.safeAddMessage("Creating output feature class with spatial reference: {0}".format(spatial_ref.name))
            
            ARCPY.CreateFeatureclass_management(
                out_path=os.path.dirname(output_features),
                out_name=os.path.basename(output_features),
                geometry_type="POLYGON",
                spatial_reference=spatial_ref
            )

            ARCPY.AddField_management(output_features, "Class", "TEXT", "", "", 50)
            ARCPY.AddField_management(output_features, "Conf", "FLOAT")
            ARCPY.AddField_management(output_features, "ClassID", "SHORT")
            ARCPY.AddField_management(output_features, "InfTime", "FLOAT")

            self.safeAddMessage("Calling inference service...")

            return_image = output_annotated is not None
            results = client.predict_image(image_path, conf_thres, iou_thres, return_image=return_image)

            if not results:
                ARCPY.AddWarning("No objects detected or service call failed")
                return

            self.safeAddMessage("Detected {0} objects".format(len(results['results'])))
            self.safeAddMessage("Inference time: {0:.3f} seconds".format(results.get('inference_time', 0)))

            if return_image and 'annotated_image' in results:
                try:
                    self.safeAddMessage("Saving annotated image to: {0}".format(output_annotated))

                    annotated_image_data = base64.b64decode(results['annotated_image'])

                    output_dir = os.path.dirname(output_annotated)
                    if output_dir and not os.path.exists(output_dir):
                        os.makedirs(output_dir)

                    with open(output_annotated, 'wb') as f:
                        f.write(annotated_image_data)

                    self.safeAddMessage("Annotated image saved successfully")

                except Exception as e:
                    self.safeAddMessage("Warning: Could not save annotated image: {0}".format(str(e)))
            elif return_image:
                self.safeAddMessage("Warning: No annotated image received from service")

            # Fixed: Use correct coordinate transformation to create features
            fields = ["SHAPE@", "Class", "Conf", "ClassID", "InfTime"]
            with ARCPY.da.InsertCursor(output_features, fields) as cursor:
                for i, result in enumerate(results['results']):
                    bbox = result['bbox']
                    class_name = result['class_name']
                    confidence = result['confidence']
                    class_id = result['class_id']

                    if len(bbox) == 4:
                        xmin_pixel, ymin_pixel, xmax_pixel, ymax_pixel = bbox
                        
                        # Convert pixel coordinates to geographic coordinates
                        # Note: Y-axis direction in image coordinate system may be opposite to geographic coordinate system
                        xmin_geo = raster_extent.XMin + xmin_pixel * cell_width
                        xmax_geo = raster_extent.XMin + xmax_pixel * cell_width
                        ymin_geo = raster_extent.YMax - ymax_pixel * cell_height  # Y-axis inversion
                        ymax_geo = raster_extent.YMax - ymin_pixel * cell_height  # Y-axis inversion
                        
                        # Debug information
                        if i < 5:  # Only show detailed information for first 5 objects
                            self.safeAddMessage("=== Object {0} Coordinate Transformation ===".format(i+1))
                            self.safeAddMessage("Pixel coordinates: ({0}, {1}) - ({2}, {3})".format(
                                xmin_pixel, ymin_pixel, xmax_pixel, ymax_pixel))
                            self.safeAddMessage("Geographic coordinates: ({0:.2f}, {1:.2f}) - ({2:.2f}, {3:.2f})".format(
                                xmin_geo, ymin_geo, xmax_geo, ymax_geo))

                        # Create polygon feature
                        array = ARCPY.Array([
                            ARCPY.Point(xmin_geo, ymin_geo),
                            ARCPY.Point(xmax_geo, ymin_geo),
                            ARCPY.Point(xmax_geo, ymax_geo),
                            ARCPY.Point(xmin_geo, ymax_geo),
                            ARCPY.Point(xmin_geo, ymin_geo)
                        ])
                        polygon = ARCPY.Polygon(array, spatial_ref)

                        cursor.insertRow([polygon, class_name, confidence, class_id, results.get('inference_time', 0)])

                        if i < 10:  # Only show first 10 detection results
                            self.safeAddMessage("Detected: {0} (confidence: {1:.3f})".format(class_name, confidence))
                    else:
                        self.safeAddMessage("Warning: Invalid bbox format for object {0}".format(i))

            self.safeAddMessage("Successfully created {0} detection features".format(len(results['results'])))

        except Exception as e:
            self.safeAddError("Error processing raster data: {0}".format(str(e)))
            import traceback
            self.safeAddError(traceback.format_exc())
            raise


class NWPURasterDetection(object):
    """
    NWPU VHR-10 Raster Detection. Only generate annotated raster image without feature classes.
    """

    def __init__(self):
        """Define the tool (tool name is the name of the class)."""
        self.label = "NWPU VHR-10 Raster Detection"
        self.description = "Generate annotated raster image only using YOLOv8 model via HTTP service"
        self.canRunInBackground = False
        self.helpContext = 50000002

    def safeAddMessage(self, message):
        """Safely add message with Unicode handling for Python 2.7"""
        try:
            if isinstance(message, unicode):
                message = message.encode('utf-8')
            elif not isinstance(message, str):
                message = str(message)
            ARCPY.AddMessage(message)
        except Exception as e:
            try:
                ARCPY.AddMessage(str(message))
            except:
                ARCPY.AddMessage("Message contains non-ASCII characters")

    def safeAddError(self, message):
        """Safely add error message with Unicode handling for Python 2.7"""
        try:
            if isinstance(message, unicode):
                message = message.encode('utf-8')
            elif not isinstance(message, str):
                message = str(message)
            ARCPY.AddError(message)
        except Exception as e:
            try:
                ARCPY.AddError(str(message))
            except:
                ARCPY.AddError("Error message contains non-ASCII characters")

    def getParameterInfo(self):
        """Define parameter definitions"""
        #### Define Parameters ####
        param0 = ARCPY.Parameter(
            displayName="Input Raster Image",
            name="input_raster",
            datatype="GPRasterLayer",
            parameterType="Required",
            direction="Input"
        )

        param1 = ARCPY.Parameter(
            displayName="Service URL",
            name="service_url",
            datatype="GPString",
            parameterType="Required",
            direction="Input"
        )
        param1.value = "http://localhost:5000/predict_image"

        param2 = ARCPY.Parameter(
            displayName="Output Raster",
            name="output_raster",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Output"
        )

        param3 = ARCPY.Parameter(
            displayName="Confidence Threshold",
            name="confidence_threshold",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        param3.value = 0.25

        param4 = ARCPY.Parameter(
            displayName="IoU Threshold",
            name="iou_threshold",
            datatype="GPDouble",
            parameterType="Optional",
            direction="Input"
        )
        param4.value = 0.45

        param5 = ARCPY.Parameter(
            displayName="Output Format",
            name="output_format",
            datatype="GPString",
            parameterType="Optional",
            direction="Input"
        )
        param5.filter.type = "ValueList"
        param5.filter.list = ["TIFF", "JPEG", "PNG", "IMG"]
        param5.value = "TIFF"

        params = [param0, param1, param2, param3, param4, param5]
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
            output_raster = parameters[2].valueAsText
            conf_thres = getNumericParameter(parameters, 3)
            iou_thres = getNumericParameter(parameters, 4)
            output_format = parameters[5].valueAsText if parameters[5].value else "TIFF"

            self.safeAddMessage("Starting NWPU VHR-10 Raster Detection...")
            self.safeAddMessage("Service URL: {0}".format(service_url))
            self.safeAddMessage("Input Raster: {0}".format(input_raster))
            self.safeAddMessage("Output Raster: {0}".format(output_raster))
            self.safeAddMessage("Output Format: {0}".format(output_format))

            # Create service client
            client = YOLOv8ServiceClient(service_url, self)

            # Process raster only
            self.process_raster_only(input_raster, output_raster, client, conf_thres, iou_thres, output_format)

            self.safeAddMessage("Raster detection completed! Annotated raster saved to: {0}".format(output_raster))

        except Exception as e:
            self.safeAddError("Error during execution: {0}".format(str(e)))
            import traceback
            self.safeAddError(traceback.format_exc())
            raise

    def process_raster_only(self, input_raster, output_raster, client, conf_thres, iou_thres, output_format):
        """Process raster and save annotated result as raster dataset"""
        try:
            self.safeAddMessage("Processing raster file...")

            if hasattr(input_raster, 'value'):
                image_path = input_raster.value
            else:
                image_path = input_raster

            self.safeAddMessage("Raster path: {0}".format(image_path))

            self.safeAddMessage("Calling raster inference service...")


            results = client.predict_image_only(image_path, conf_thres, iou_thres)

            if not results:
                ARCPY.AddWarning("No objects detected or service call failed")
                return

            self.safeAddMessage("Detected {0} objects".format(results.get('detections_count', 0)))
            self.safeAddMessage("Inference time: {0:.3f} seconds".format(results.get('inference_time', 0)))


            if 'annotated_image' in results:
                try:
                    self.safeAddMessage("Saving annotated raster to: {0}".format(output_raster))

                    annotated_image_data = base64.b64decode(results['annotated_image'])


                    temp_dir = tempfile.gettempdir()
                    temp_image_path = os.path.join(temp_dir, "temp_annotated.jpg")

                    with open(temp_image_path, 'wb') as f:
                        f.write(annotated_image_data)


                    self.safeAddMessage("Converting to raster format: {0}".format(output_format))


                    if output_format.upper() == "TIFF":
                        output_path = output_raster if output_raster.lower().endswith('.tif') else output_raster + ".tif"
                        ARCPY.CopyRaster_management(temp_image_path, output_path,
                                                   pixel_type="8_BIT_UNSIGNED",
                                                   format="TIFF")
                    elif output_format.upper() == "JPEG":
                        output_path = output_raster if output_raster.lower().endswith('.jpg') else output_raster + ".jpg"
                        ARCPY.CopyRaster_management(temp_image_path, output_path,
                                                   pixel_type="8_BIT_UNSIGNED",
                                                   format="JPEG")
                    elif output_format.upper() == "PNG":
                        output_path = output_raster if output_raster.lower().endswith('.png') else output_raster + ".png"
                        ARCPY.CopyRaster_management(temp_image_path, output_path,
                                                   pixel_type="8_BIT_UNSIGNED",
                                                   format="PNG")
                    else:  # IMG
                        output_path = output_raster if output_raster.lower().endswith('.img') else output_raster + ".img"
                        ARCPY.CopyRaster_management(temp_image_path, output_path,
                                                   pixel_type="8_BIT_UNSIGNED",
                                                   format="IMAGINE Image")


                    try:
                        os.remove(temp_image_path)
                    except:
                        pass

                    self.safeAddMessage("Annotated raster saved successfully as {0}".format(output_format))


                    if 'results' in results:
                        for i, result in enumerate(results['results']):
                            if i < 10:  # Only show first 10 detection results
                                class_name = result['class_name']
                                confidence = result['confidence']
                                self.safeAddMessage("Detected: {0} (confidence: {1:.3f})".format(class_name, confidence))

                except Exception as e:
                    self.safeAddError("Error saving annotated raster: {0}".format(str(e)))
                    raise
            else:
                self.safeAddError("No annotated image received from service")
                raise Exception("Service did not return annotated image")

        except Exception as e:
            self.safeAddError("Error processing raster data: {0}".format(str(e)))
            raise


class YOLOv8ServiceClient(object):
    """YOLOv8 Service Client"""

    def __init__(self, service_url, tool_instance=None):
        self.service_url = service_url
        self.tool_instance = tool_instance

    def log(self, message):
        """Log message"""
        if self.tool_instance:
            self.tool_instance.safeAddMessage(message)
        else:
            print(message)

    def predict_image(self, image_path, conf_thres=0.25, iou_thres=0.45, return_image=False):
        """Predict single image with option to return annotated image"""
        try:
            if not os.path.exists(image_path):
                self.log("Image file does not exist: {0}".format(image_path))
                return None

            with open(image_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')

            request_data = json.dumps({
                'image': image_data,
                'conf_thres': conf_thres,
                'iou_thres': iou_thres,
                'return_image': return_image
            })

            req = urllib2.Request(self.service_url, request_data, {'Content-Type': 'application/json'})
            response = urllib2.urlopen(req, timeout=60)
            result = json.loads(response.read())

            if result.get('success'):
                detections_count = result.get('detections_count', 0)
                self.log("Inference successful: detected {0} objects".format(detections_count))

                if return_image and 'annotated_image' in result:
                    self.log("Annotated image received from server")

                return result
            else:
                error_msg = result.get('error', 'Unknown error')
                self.log("Inference failed: {0}".format(error_msg))
                return None

        except Exception as e:
            self.log("Service call failed: {0}".format(str(e)))
            return None

    def predict_image_only(self, image_path, conf_thres=0.25, iou_thres=0.45):
        """Predict single image and return only annotated image"""
        try:
            if not os.path.exists(image_path):
                self.log("Image file does not exist: {0}".format(image_path))
                return None

            with open(image_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')

            request_data = json.dumps({
                'image': image_data,
                'conf_thres': conf_thres,
                'iou_thres': iou_thres,
                'return_image': True
            })


            image_service_url = self.service_url
            if '/predict' in image_service_url:
                image_service_url = image_service_url.replace('/predict', '/predict_image')

            self.log("Calling image service: {0}".format(image_service_url))

            req = urllib2.Request(image_service_url, request_data, {'Content-Type': 'application/json'})
            response = urllib2.urlopen(req, timeout=60)
            result = json.loads(response.read())

            if result.get('success'):
                detections_count = result.get('detections_count', 0)
                self.log("Image inference successful: detected {0} objects".format(detections_count))

                if 'annotated_image' not in result:
                    self.log("Warning: No annotated image in response")

                return result
            else:
                error_msg = result.get('error', 'Unknown error')
                self.log("Image inference failed: {0}".format(error_msg))
                return None

        except Exception as e:
            self.log("Image service call failed: {0}".format(str(e)))
            return None

    def health_check(self):
        """Health check"""
        try:
            health_url = self.service_url.replace('/predict', '/health')
            if '/predict_image' in health_url:
                health_url = health_url.replace('/predict_image', '/health')

            req = urllib2.Request(health_url)
            response = urllib2.urlopen(req, timeout=10)
            result = json.loads(response.read())
            return result.get('status') == 'healthy'
        except:
            return False


# Dependency check
try:
    import numpy as np
except ImportError:
    ARCPY.AddError("Please ensure numpy is installed in the ArcGIS Python environment")

# Example usage
if __name__ == "__main__":
    # Test service client
    client = YOLOv8ServiceClient("http://localhost:5000/predict")

    # Health check
    if client.health_check():
        print("Service is healthy")
    else:
        print("Service is unavailable")
