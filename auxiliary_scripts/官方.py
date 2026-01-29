"""
Source Name:   Space-Time Pattern Mining.pyt
Version:       ArcGIS Pro / 10.3
Author:        Environmental Systems Research Institute Inc.
Description:   Python tool to analyze spatial and temporal pattern of a 3-D
               space time cube in netCDF4 format.
"""

import arcpy as ARCPY

######################### Globals ####################################
supportSumType = ["MIN", "MAX", "MEAN", "SUM"]
supportDist = ["Feet", "Meters", "Kilometers", "Miles"]
supportTime = ["Seconds", "Minutes", "Hours", "Days", "Weeks",
               "Months", "Years"]
denomTypes = ['SmallInteger', 'Integer', 'Single', 'Double']
analysisMask = ["EMERGING", "OUTLIER_"]

plural2Singular = {"feet": "Foot", "us_feet": "US Foot", "meters": "Meter",
                   "kilometers": "Kilometer", "miles": "Mile", "us miles": "US Mile"}
Singular2Plural = {"foot": "Feet", "us_foot": "US Feet", "meter": "Meters",
                   "kilometer": "Kilometers", "mile": "Miles", "us mile": "US Miles"}

supportConcepts = ["FIXED_DISTANCE", "K_NEAREST_NEIGHBORS",
                   "CONTIGUITY_EDGES_ONLY", "CONTIGUITY_EDGES_CORNERS"]

supportAverageAs = ["ENTIRE_CUBE", "NEIGHBORHOOD_TIME_STEP",
                    "INDIVIDUAL_TIME_STEP"]

localOutlierTypes = ["LOCAL_OUTLIER_ANALYSIS_RESULTS",
                     "PERCENTAGE_OF_LOCAL_OUTLIERS",
                     "LOCAL_OUTLIER_IN_MOST_RECENT_TIME_PERIOD",
                     "LOCATIONS_WITHOUT_SPATIAL_NEIGHBORS"]

localOutlierFiles = ["LocalOutlier",
                     "PercentOutliers",
                     "MostRecentOutliers",
                     "NoSpatialNeighbors"]

gridVars2Ignore = ['time_step_ID', 'location_ID']
panelVars2Ignore = ['time_step_ID', 'location_ID', 'TEMPORAL_AGGREGATION_COUNT',
                    'PREDICTION_BINARY_MASK']


######################### General Functions ###########################

def uniquePredictionInfo(fieldNames, predTypes):
    outFieldNames = []
    outPredTypes = []
    testInfo = set([])
    for fieldInd, fieldName in enumerate(fieldNames):
        keyValue = fieldName + ";" + predTypes[fieldInd]
        if keyValue not in testInfo:
            testInfo.add(keyValue)
            outFieldNames.append(fieldName)
            outPredTypes.append(predTypes[fieldInd])

    return outFieldNames, outPredTypes


def uniqueAggregationInfo(fieldNames, aggTypes, predTypes):
    outFieldNames = []
    outAggTypes = []
    outPredTypes = []
    testInfo = set([])
    for fieldInd, fieldName in enumerate(fieldNames):
        keyValue = fieldName + ";" + aggTypes[fieldInd] + ";" + predTypes[fieldInd]
        if keyValue not in testInfo:
            testInfo.add(keyValue)
            outFieldNames.append(fieldName)
            outAggTypes.append(aggTypes[fieldInd])
            outPredTypes.append(predTypes[fieldInd])

    return outFieldNames, outAggTypes, outPredTypes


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


def getCorrectUnit(unit, singular=True):
    unitFound = None
    try:
        unitFound = plural2Singular[unit.lower()]
    except:
        pass

    if not unitFound:
        try:
            unitFound = Singular2Plural[unit.lower()]
            return unitFound
        except:
            pass
    else:
        return Singular2Plural[unitFound]


def humanReadableFloatStr(value, unit, formatStr="%0.2f"):
    """Returns a human readable string version of a float or integer. (1)

    INPUT:
    value (float/int): input value
    unit (str) : unit
    OUTPUT:
    strValue (str): human readable string value
    """
    import locale as LOCALE
    intValue = round(value)
    remainder = value - intValue
    if compareFloat(remainder, 0.0):
        strValue = "%i" % value
        if strValue == "1":
            unitText = getCorrectUnit(unit)
        else:
            unitText = getCorrectUnit(unit, False)
    else:
        strValue = LOCALE.format(formatStr, value)
        strValue = strValue.strip("0")
        if strValue[-1] == ".":
            strValue = strValue[0:-1]
        unitText = getCorrectUnit(unit, False)

    return strValue + " " + unitText


def returnScratchWorkSpace():
    """Returns the Scratch Temp Workspace for Intermediate Computation.

    OUTPUT:
    scratchWS (str): path to the scratch workspace
    """

    scratchWS = ARCPY.env.scratchWorkspace
    if not scratchWS:
        scratchWS = ARCPY.GetSystemEnvironment("TEMP")

    scratchExists = ARCPY.Exists(scratchWS)
    if not scratchExists:
        scratchWS = ARCPY.GetSystemEnvironment("TEMP")
        tempExists = ARCPY.Exists(scratchWS)
        if not tempExists:
            scratchWS = ARCPY.GetSystemEnvironment("CWD")

    return scratchWS


def returnScratchName(prefix, fileType="FEATURECLASS",
                      scratchWS=None, extension=None):
    """Returns a Scratch File Name for Intermediate Computation. (1)

    INPUTS:
    prefix (str): file prefix
    fileType {str, FEATURECLASS}: type of scratch file
    scratchWS {str, NONE}: path to the scratch workspace desired
    extension {str, None}: extension for the file

    OUTPUT:
    scratchName (str): path to the scratch file

    NOTES:
    (1) This method supports all the file types (dataType) set out by
        ARCPY.CreateScratchName().  The '.dbf' or 'shp' extensions are
        resolved based on the location.  The "TEXT" option has been
        added and uses the ARCPY.CreateUniqueName() method.  The extension
        option is ignored for all dataTypes except for "TEXT";  It will
        be dropped as well if the workspace is not a "Folder".
    """
    import os as OS
    #### Set Workspace ####
    if not scratchWS:
        scratchWS = returnScratchWorkSpace()
    descWS = ARCPY.Describe(scratchWS)
    baseType = descWS.DataType

    #### Remove Any Extension From Prefix ####
    prefix = OS.path.splitext(prefix)[0]

    #### Solve Based on File Type ####
    fileType = fileType.upper()
    if fileType == "TEXT":
        if baseType.upper() == "FOLDER":
            if extension:
                extension = "." + extension.strip(".")
                scratchName = prefix + extension.lower()
                scratchName = ARCPY.CreateUniqueName(scratchName,
                                                     scratchWS)
            else:
                scratchName = ARCPY.CreateUniqueName(prefix, scratchWS)
        else:
            scratchName = ARCPY.CreateUniqueName(prefix, scratchWS)

    else:
        scratchName = ARCPY.CreateScratchName(prefix, "", fileType, scratchWS)
        if baseType.upper() == "FOLDER":
            if fileType == "TABLE":
                scratchName += ".dbf"
        else:
            scratchName = scratchName.strip(".shp")

    return scratchName


def isNumeric(x):
    try:
        x + 1
        return True
    except TypeError:
        return False


def strToFloat(floatAsStr):
    """Robust Methodology to Convert to and From Alternative Locale Decimals.

    INPUT:
    floatAsStr (str): numeric rep of a float

    RETURN:
    value (float): resulting float
    """
    import locale as LOCALE

    if isNumeric(floatAsStr):
        return float(floatAsStr)
    else:
        sep = LOCALE.localeconv()['decimal_point']
        sepTypes = [",", "."]
        sepTypes.remove(sep)
        if sep in floatAsStr:
            return LOCALE.atof(floatAsStr)
        else:
            if sepTypes[0] in floatAsStr:
                newStr = floatAsStr.replace(sepTypes[0], sep)
                return LOCALE.atof(newStr)
            else:
                return float(floatAsStr)


def compareFloat(a, b, rTol=.00001, aTol=.00000001):
    """Uses the same formula numpy's allclose function:

    INPUTS:
    a (float): float to be compared
    b (float): float to be compared
    rTol (float): relative tolerance
    aTol (float): absolute tolerance

    OUTPUT:
    return (boolean): true if |a - b| < aTol + (rTol * |b|)
    """

    try:
        if abs(a - b) < aTol + (rTol * abs(b)):
            return True
        else:
            return False
    except:
        return False


def getLinearUnitFloat(paramValue):
    import locale as LOCALE
    value, unit = str(paramValue).split()
    return LOCALE.atof(value)


def getNumericParameter(params, paramNum):
    """Obtains "optional" Float and Int parameters.

    INPUTS:
    paramNum (int): parameter number

    RETURN (float/int, None): parameter value if set, None otherwise.
    """

    value = params[paramNum].value
    if compareFloat(value, 0.0):
        strValue = params[paramNum].valueAsText
        if strValue == "#" or strValue == "":
            value = None

    return value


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


def getMultiFieldParameter(params, paramNum):
    """Obtains "optional" Field Parameters.

    INPUTS:
    paramNum (int): parameter number

    RETURN (float/int, None): parameter value if set, None otherwise.

    """

    value = params[paramNum].valueAsText
    if type(value) is list:
        if len(value):
            value = [i.upper() for i in value.split(";")]
        else:
            value = None

    else:
        if value == "#" or value == "":
            value = None
        else:
            value = [i.upper() for i in value.split(";")]

    return value


def returnOutputSpatialRef(inputSpatialRef, outputFC=None):
    """Returns a spatial reference object for output and analysis based
    on the hierarchical setting. (1)

    INPUTS:
    inputSpatialRef (obj): input spatial reference object
    outputFC (str): catalog path to the output feature class (2)

    OUTPUT:
    spatialRef (class): spatial reference object

    NOTES:
    (1) Hierarchy for Spatial Reference:
        Feature Data Set --> Environment Settings --> Input Feature Class
    (2) The outputFC can be an input feature for models with no feature
        class output.
    """

    if outputFC is None:
        spatialRef = setEnvSpatialReference(inputSpatialRef)
    else:
        dirName = OS.path.dirname(outputFC)
        descDir = ARCPY.Describe(dirName)
        dirType = descDir.DataType
        if dirType == "FeatureDataset":
            #### Set to FeatureDataset if True ####
            spatialRef = descDir.SpatialReference
        else:
            spatialRef = setEnvSpatialReference(inputSpatialRef)

    return spatialRef


def setEnvSpatialReference(inputSpatialRef):
    """Returns a spatial reference object of Env Setting if exists.

    INPUTS:
    inputSpatialRef (obj): input spatial reference object

    OUTPUT:
    spatialRef (class): spatial reference object
    """

    envSetting = ARCPY.env.outputCoordinateSystem
    if envSetting is not None:
        #### Set to Environment Setting ####
        spatialRef = envSetting
    else:
        spatialRef = inputSpatialRef

    return spatialRef


def enableParameters(enable=[], disable=[]):
    """ enable and disable list of parameters
    """
    for i in enable:
        if i is not None:
            i.enabled = True
    for j in disable:
        if j is not None:
            j.enabled = False


def getFieldType(inputData, nameField):
    """ Get field type from input
    """
    try:
        info = ARCPY.Describe(inputData)
        for field in info.fields:
            if field.name.upper() == nameField:
                return field.type.upper()
    except:
        pass
    return None


def getShapeType(inputData):
    """ Get shape type from input
    """
    shape = None
    try:
        info = ARCPY.Describe(inputData)
        return info.shapeType.upper()
    except:
        pass
    return shape


def isInGDB(input):
    """Returns whether the input dataset is inside of gdb.

    INPUTS:
    inputFC (str): catalogue path to the feature class

    OUTPUT:
    return (bool): is inside of gdb
    """
    inGDB = False
    try:
        d = ARCPY.Describe(input)
        path = str(d.CatalogPath)
        path = path.upper()
        if ".GDB" in path:
            inGDB = True
        else:
            inGDB = False
    except:
        pass
    return inGDB


def isShapeFile(inputFC):
    """Returns whether the input feature class is a shapefile.

    INPUTS:
    inputFC (str): catalogue path to the feature class

    OUTPUT:
    return (bool): is the inputFC a shapefile?
    """
    import os as OS
    shpFileBool = False
    baseFile = OS.path.basename(inputFC)
    try:
        splitBase = baseFile.split(".")
        if splitBase[-1].upper() == "SHP":
            shpFileBool = True
    except:
        pass

    return shpFileBool


############################ Cube Methods #############################

def isCube(dataset):
    """Returns a boolean for whether the input netcdf file is a cube.

    INPUTS:
    netcdfFile (str): path to the netcdf file
    """

    validStr = 'Space-Time Pattern Mining'
    try:
        if validStr in dataset.description:
            return True
        else:
            return False
    except:
        return False


def isPanel(dataset):
    """Returns a boolean for whether the input netcdf file is a cube.

    INPUTS:
    netcdfFile (str): path to the netcdf file
    """

    validStr = 'Space-Time Pattern Mining Panel Cube'
    try:
        if validStr in dataset.description:
            return True
        else:
            return False
    except:
        return False


def isPanelFromFile(ncFile):
    import netCDF4 as NET

    try:
        dataset = NET.Dataset(ncFile, keepweakref=True)
        isPanelCube = isPanel(dataset)
        dataset.close()
    except:
        isPanelCube = False

    return isPanelCube


def isHexagonCube(dataset):
    try:
        aggType = dataset.agg_shape_type
        return aggType == "HEXAGON_GRID"
    except:
        return False


def setLayerNameFromDataset(renderLayerFile, dataset):
    if isPanel(dataset):
        if dataset.agg_shape_type.upper() != "POLYGON":
            renderLayerFile += "_points"

    if isPro():
        renderLayerFile += ".lyrx"
    else:
        renderLayerFile += ".lyr"

    return renderLayerFile


def setLayerNameFromCube(renderLayerFile, cube):
    if not cube.isPolygon:
        renderLayerFile += "_points"

    if isPro():
        renderLayerFile += ".lyrx"
    else:
        renderLayerFile += ".lyr"

    return renderLayerFile


def getRateNames(dataset, removeSTD=False):
    rates = []
    try:
        rateInfo = dataset.rate_info
        rateInfo = rateInfo.split(";")
        for rate in rateInfo:
            rateName, rateType = rate.split(",")
            if removeSTD:
                if rateType == "EMPIRICAL_BAYES_STANDARDIZED":
                    rates.append(rateName)
            else:
                rates.append(rateName)
    except:
        pass

    return rates


def getTimeInfo(dataset, isStartTime=False):
    """Returns the reference time

    INPUT:
        dataset (obj): netCDF4 object
        isStartTime (bool): boolean for time alignment
    """
    if isStartTime:
        try:
            refTime = dataset.first_start_time
        except:
            refTime = dataset.start_time
    else:
        try:
            refTime = dataset.last_end_time
        except:
            refTime = dataset.end_end_time
    return refTime


def getCoreCubeVariables(dataset, removeAnalysis=False, removeSTD=False):
    varNames = []

    #### Set Analysis Mask ####
    if removeAnalysis:
        m = analysisMask
    else:
        m = []

    #### Get Core Variables ####
    for varName in dataset.variables:
        if varName[-10:] == '_TREND_BIN' and varName[0:8] not in m:
            varNames.append(varName[:-10])

    #### Remove STD Rates ####
    if removeSTD:
        try:
            rateInfo = dataset.rate_info
            rateInfo = rateInfo.split(";")
            for rate in rateInfo:
                rateName, rateType = rate.split(",")
                if rateType == "EMPIRICAL_BAYES_STANDARDIZED":
                    if rateName in varNames:
                        varNames.remove(rateName)
        except:
            pass

    return varNames


def getGroupList2D(dataset, inputVar):
    varNames = list(dataset.variables.keys())
    isPanelCube = isPanel(dataset)
    if isPanelCube:
        groupList = ["TRENDS"]
    else:
        groupList = ["LOCATIONS_WITH_DATA", "TRENDS"]

    if "EMERGING_{0}_TREND_BIN".format(inputVar) in varNames:
        groupList.append("HOT_AND_COLD_SPOT_TRENDS")
    if "EMERGING_{0}_CATEGORY".format(inputVar) in varNames:
        groupList.append("EMERGING_HOT_SPOT_ANALYSIS_RESULTS")
    if "OUTLIER_{0}_TYPE".format(inputVar) in varNames:
        groupList += localOutlierTypes
    if isPanelCube:
        rateNames = getRateNames(dataset, removeSTD=False)
        if inputVar not in rateNames:
            groupList.append("NUMBER_OF_ESTIMATED_BINS")
    else:
        if inputVar != "COUNT":
            rateNames = getRateNames(dataset, removeSTD=False)
            if inputVar not in rateNames:
                groupList.append("LOCATIONS_EXCLUDED_FROM_ANALYSIS")
                groupList.append("NUMBER_OF_ESTIMATED_BINS")

    return groupList


def getGroupList3D(dataset, inputVar):
    varNames = list(dataset.variables.keys())
    groupList = ["VALUE"]
    if "EMERGING_{0}_TREND_BIN".format(inputVar) in varNames:
        groupList.append("HOT_AND_COLD_SPOT_RESULTS")
    if "OUTLIER_{0}_TYPE".format(inputVar) in varNames:
        groupList.append("LOCAL_OUTLIER_RESULTS")
    if inputVar != "COUNT":
        rateNames = getRateNames(dataset, removeSTD=False)
        if inputVar not in rateNames:
            groupList.append("ESTIMATED_BINS")

    return groupList


def getCoreFCVariables(inputFC):
    d = ARCPY.Describe(inputFC)
    return [i.name for i in d.fields if i.type in denomTypes]


def checkVersion(dataset):
    if isCube(dataset):
        try:
            versionStr = dataset.source
            name, version = versionStr.split(";")
            versionInfo = version.split(".")
            major = float(versionInfo[0])
            if len(versionInfo) > 2:
                minor = float(".".join(versionInfo[1:]))
            else:
                minor = float(versionInfo[-1])
            return (major, minor)
        except:
            return (0, 0)
    else:
        return (0, 0)


def getCubeAlignment(dataset):
    """Decision as to whether the Cube has an alignment and which way it is aligned."""

    try:
        alignmentStr = dataset.alignment
        major, minor = checkVersion(dataset)
        if major == 10:
            base = 3.0
        elif major == 1:
            base = 0.0
        else:
            base = 9999.
        versionWithAlignment = minor - base
        if versionWithAlignment >= 0:
            if 'START' in alignmentStr.upper():
                #### Has Alignment, Is Start Time ####
                return (True, True)
            else:
                #### Has Alignment, Not Start Time ####
                return (True, False)
        else:
            #### No Alignment, Not Start Time ####
            return (False, False)
    except:
        return (False, False)


class Toolbox(object):
    def __init__(self):
        """Define the toolbox (the name of the toolbox is the name of the
        .pyt file)."""
        self.label = "Space Time Pattern Mining Tools"
        self.alias = "stpm"
        self.helpContext = 50

        #### List of tool classes associated with this toolbox ####
        self.tools = [CreateSpaceTimeCube,
                      EmergingHotSpotAnalysis, LocalOutlierAnalysis,
                      VisualizeSpaceTimeCube2D, VisualizeSpaceTimeCube3D]


class CreateSpaceTimeCube(object):
    """
    Create Space-Time Cube. Aggregate point counts or summarize variables to a
    space-time cube.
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
        self.label = "Create Space Time Cube By Aggregating Points"
        self.description = "Geoprocessing tool that aggregates point features into a netCDF space-time cube."
        self.canRunInBackground = False
        self.helpContext = 50000001

    def getParameterInfo(self):
        """Define parameter definitions"""
        #### Local Imports ####
        import sys as SYS

        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="Input Features",
                                 name="in_features",
                                 datatype="GPFeatureLayer",
                                 parameterType="Required",
                                 direction="Input")
        param0.filter.list = ["Point"]

        param1 = ARCPY.Parameter(displayName="Output Space Time Cube",
                                 name="output_cube",
                                 datatype="DEFile",
                                 parameterType="Required",
                                 direction="Output")
        param1.filter.list = ['nc']

        param2 = ARCPY.Parameter(displayName="Time Field",
                                 name="time_field",
                                 datatype="Field",
                                 parameterType="Required",
                                 direction="Input")
        param2.filter.list = ['Date']
        param2.parameterDependencies = [param0.name]

        param3 = ARCPY.Parameter(displayName="Template Cube",
                                 name="template_cube",
                                 datatype="DEFile",
                                 parameterType="Optional",
                                 direction="Input")
        param3.filter.list = ['nc']

        param4 = ARCPY.Parameter(displayName="Time Step Interval",
                                 name="time_step_interval",
                                 datatype="GPTimeUnit",
                                 parameterType="Optional",
                                 direction="Input")
        if SYS.version_info.major == 3:
            param4.filter.list = supportTime

        param5 = ARCPY.Parameter(displayName="Time Step Alignment",
                                 name="time_step_alignment",
                                 datatype="GPString",
                                 parameterType="Optional",
                                 direction="Input")
        param5.filter.type = "ValueList"
        param5.filter.list = ["END_TIME", "START_TIME", "REFERENCE_TIME"]
        param5.value = "END_TIME"

        param6 = ARCPY.Parameter(displayName="Reference Time",
                                 name="reference_time",
                                 datatype="GPDate",
                                 parameterType="Optional",
                                 direction="Input")

        param7 = ARCPY.Parameter(displayName="Distance Interval",
                                 name="distance_interval",
                                 datatype="GPLinearUnit",
                                 parameterType="Optional",
                                 direction="Input")
        if SYS.version_info.major == 3:
            param7.filter.list = supportDist

        param8 = ARCPY.Parameter(displayName="Summary Fields",
                                 name="summary_fields",
                                 datatype="GPValueTable",
                                 parameterType="Optional",
                                 direction="Input")
        param8.parameterDependencies = [param0.name]
        param8.columns = [['Field', 'Field'], ['GPString', 'Statistic'], ['GPString', 'Fill Empty Bins with']]
        param8.filters[0].list = ["Double", "Float", "Short", "Long"]
        param8.filters[1].type = "ValueList"
        param8.filters[1].list = ["SUM", "MEAN", "MIN", "MAX", "STD", "MEDIAN"]
        param8.filters[2].type = "ValueList"
        param8.filters[2].list = ["ZEROS", "SPATIAL_NEIGHBORS", "SPACE_TIME_NEIGHBORS", "TEMPORAL_TREND"]

        param9 = ARCPY.Parameter(displayName="Aggregation Shape Type",
                                 name="aggregation_shape_type",
                                 datatype="GPString",
                                 parameterType="Optional",
                                 direction="Input")
        param9.filter.type = "ValueList"
        param9.filter.list = ["FISHNET_GRID", "HEXAGON_GRID"]
        param9.value = "FISHNET_GRID"

        params = [param0, param1, param2, param3, param4, param5,
                  param6, param7, param8, param9]

        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        import locale as LOCALE
        import math as MATH
        import netCDF4 as NET
        import os as OS

        hexScale = MATH.sqrt(3.0)

        if paramChanged(parameters[1]):
            try:
                ncPath = parameters[1].value.value
                ncName, ncExt = OS.path.splitext(ncPath)
                if ncExt != ".nc":
                    parameters[1].value = ncName + ".nc"
            except:
                pass

        timeStepAlighment = parameters[5].value
        if timeStepAlighment:
            parameters[5].value = timeStepAlighment.upper().replace(" ", "_")
        parameters[6].enabled = False
        if "REFERENCE_TIME" in parameters[5].value:
            parameters[6].enabled = True
        else:
            parameters[6].enabled = False

        if paramChanged(parameters[3]):
            try:
                ncFile = parameters[3].value.value
                dataset = NET.Dataset(ncFile, keepweakref=True)
                cubeBool = isCube(dataset)
                if cubeBool:
                    #### Populate the Reference Dataset Aggregation Info ####
                    timeSize = dataset.time_size
                    timeUnit = dataset.time_unit
                    parameters[4].value = str(timeSize) + " " + timeUnit
                    parameters[5].value = "REFERENCE_TIME"
                    hasAlignment, isStartTime = getCubeAlignment(dataset)
                    refTime = getTimeInfo(dataset, isStartTime)
                    parameters[6].value = refTime
                    cellSize = dataset.user_cell_size
                    cellUnit = dataset.user_cell_unit
                    if '_US' in cellUnit:
                        cellUnit = cellUnit.replace("_US", "")

                    try:
                        aggType = dataset.agg_shape_type
                    except:
                        aggType = "FISHNET_GRID"

                    cellSizeFloat = strToFloat(cellSize)

                    if aggType == "HEXAGON_GRID":
                        userDistanceInterval = cellSizeFloat * hexScale
                    else:
                        userDistanceInterval = cellSizeFloat

                    interUnit = humanReadableFloatStr(userDistanceInterval, cellUnit)
                    parameters[7].value = interUnit
                    parameters[9].value = aggType

                    #### Grey out Aggregation Info Field ####
                    parameters[4].enabled = False
                    parameters[5].enabled = False
                    parameters[6].enabled = False
                    parameters[7].enabled = False
                    parameters[9].enabled = False
                dataset.close()
            except:
                pass

        else:
            parameters[4].enabled = True
            parameters[5].enabled = True
            parameters[7].enabled = True
            parameters[9].enabled = True

        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        import os as OS
        import locale as LOCALE
        import math as MATH
        import netCDF4 as NET

        hexScale = MATH.sqrt(3.0)
        if parameters[3].altered:
            if parameters[3].value:
                try:
                    cubeStr = parameters[3].value.value
                    dataset = NET.Dataset(cubeStr, keepweakref=True)

                    panelBool = isPanel(dataset)
                    if panelBool:
                        parameters[3].setIDMessage("ERROR", 110046)
                    else:
                        cubeBool = isCube(dataset)
                        if not cubeBool:
                            #### Not a Cube ####
                            cubeDir, cubeFile = OS.path.split(cubeStr)
                            parameters[3].setIDMessage("ERROR", 110003, cubeFile)
                        else:
                            hasAlignment, isStartTime = getCubeAlignment(dataset)
                            if not hasAlignment:
                                parameters[3].setIDMessage("ERROR", 110062)

                    dataset.close()
                except:
                    pass

        if parameters[4].altered:
            if parameters[4].value:
                value, unit = str(parameters[4].value).split()
                try:
                    if int(value) <= 0:
                        parameters[4].setIDMessage("ERROR", 110047)
                except:
                    parameters[4].setIDMessage("ERROR", 110007)

        if parameters[5].value.upper() == "REFERENCE_TIME":
            if not parameters[6].value:
                parameters[6].setIDMessage("ERROR", 110012)

        if parameters[7].altered:
            if parameters[7].value:
                value = getLinearUnitFloat(parameters[7].value)
                if value <= 0.0:
                    parameters[7].setIDMessage("ERROR", 110048)

        if parameters[8].altered:
            try:
                entry = [f.split(" ") for f in parameters[8].valueAsText.split(";")]
                for field, agg, summary in entry:
                    if field in ["", "#"]:
                        parameters[8].setIDMessage("ERROR", 110118)
            except:
                pass

        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        import numpy as NUM
        import SSCubeObject as SSCO
        import SSCube as CUBE
        import SSCubeUtilities as CUTILS
        import SSUtilities as UTILS
        import arcpy.management as DM
        import locale as LOCALE

        #### User Defined Inputs ####
        inputFC = parameters[0].valueAsText
        outputCube = parameters[1].valueAsText
        timeField = getTextParameter(parameters, 2, fieldName=True)
        refCube = getTextParameter(parameters, 3)
        timeInterval = parameters[4].valueAsText
        timeAlignment = parameters[5].valueAsText
        refTime = parameters[6].value
        distInterval = parameters[7].valueAsText
        aggVT = parameters[8].valueAsText
        aggShapeType = parameters[9].valueAsText

        #### Get Field Info ####
        if aggVT:
            aggEntry = [f.split(" ") for f in aggVT.split(";")]
            aggFields = [f[0].upper() for f in aggEntry]
            aggTypes = [f[1].upper().replace(" ", "_") for f in aggEntry]
            predTypes = [f[2].upper().replace(" ", "_") for f in aggEntry]
        else:
            aggFields = aggTypes = predTypes = []

        #### Assess Env Vars ####
        if refCube:
            refSSCube = CUBE.SSCube(refCube)
            explicitSpatialRef = refSSCube.spatialReference
            extent = refSSCube.extent
            refSSCube.close()
        else:
            d = ARCPY.Describe(inputFC)
            explicitSpatialRef = returnOutputSpatialRef(d.SpatialReference)
            if ARCPY.env.extent != "":
                extent = ARCPY.env.extent
            else:
                extent = None
                #### Select Using Extent ####

        if extent is not None:
            if extent.spatialReference is None:
                ARCPY.AddIDMessage("ERROR", 110066)
                raise SystemExit()

            #### Select Via Extent ####
            if extent.spatialReference.name != explicitSpatialRef.name:
                extent = extent.projectAs(explicitSpatialRef)

            makeFeatureLayerNoExtent = UTILS.clearExtent(DM.MakeFeatureLayer)
            selectLocationNoExtent = UTILS.clearExtent(DM.SelectLayerByLocation)
            featureLayer = "InputCube_FC"
            makeFeatureLayerNoExtent(inputFC, featureLayer)
            selectionType = UTILS.getSelectionType(featureLayer)
            selectLocationNoExtent(featureLayer, "INTERSECT",
                                   extent.polygon, "#",
                                   selectionType)
            tempFC = True
        else:
            featureLayer = inputFC
            tempFC = False

        #### Create New Cube Object ####
        ssco = SSCO.SSCubeObject(featureLayer, referenceCube=refCube)
        ssco.obtainData(timeField, timeInterval, timeAlignment, refTime,
                        distInterval, aggShapeType=aggShapeType,
                        fields=aggFields, aggregateTypes=aggTypes,
                        predictionTypes=predTypes)

        #### Create SSCube ####
        cube = CUBE.SSCube(outputCube, cubeObj=ssco)
        cube.buildCubeReport(ssco.fieldNames)

        #### Add Mann-Kendall Trend Stats ####
        for varName in ssco.fieldNames:
            cube.mannKendall(varName)

        #### Clean Up ####
        cube.close()

        if tempFC:
            try:
                DM.Delete(featureLayer)
            except:
                pass
        return


class EmergingHotSpotAnalysis(object):
    """
    Emerging Hot Spot Analysis. Combined Mann Kendall Trending Analysis with
    Space-Time Hot Spot Analysis to identify Emerging Hot/ Cold Spots on
    Space-Time incidents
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
        self.label = "Emerging Hot Spot Analysis"
        self.description = "Geoprocessing tool that identifies trends in the clustering of space-time point data."
        self.canRunInBackground = False
        self.helpContext = 50000002

    def getParameterInfo(self):
        """Define parameter definitions"""

        isProValue = isPro()

        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="Input Space Time Cube",
                                 name="in_cube",
                                 datatype="DEFile",
                                 parameterType="Required",
                                 direction="Input")
        param0.filter.list = ['nc']

        param1 = ARCPY.Parameter(displayName="Analysis Variable",
                                 name="analysis_variable",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")

        param2 = ARCPY.Parameter(displayName="Output Features",
                                 name="output_features",
                                 datatype="DEFeatureClass",
                                 parameterType="Required",
                                 direction="Output")

        param3 = ARCPY.Parameter(displayName="Neighborhood Distance",
                                 name="neighborhood_distance",
                                 datatype="GPLinearUnit",
                                 parameterType="Optional",
                                 direction="Input")
        if isProValue:
            param3.filter.list = supportDist

        param4 = ARCPY.Parameter(displayName="Neighborhood Time Step",
                                 name="neighborhood_time_step",
                                 datatype="GPLong",
                                 parameterType="Optional",
                                 direction="Input")
        param4.filter.type = "Range"
        param4.filter.list = [1, 10]
        param4.value = 1

        param5 = ARCPY.Parameter(displayName="Polygon Analysis Mask",
                                 name="polygon_mask",
                                 datatype="GPFeatureLayer",
                                 parameterType="Optional",
                                 direction="Input")
        param5.filter.list = ["Polygon"]

        #### Initialize Output Schema ####
        param2.parameterDependencies = [param0.name]
        param2.schema.featureTypeRule = "AsSpecified"
        param2.schema.featureType = "Simple"
        param2.schema.geometryTypeRule = "AsSpecified"
        param2.schema.geometryType = "Polygon"
        param2.schema.fieldsRule = "None"

        #### Pack Parameters ####
        params = [param0, param1, param2, param3, param4, param5]

        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        import os as OS
        import sys as SYS
        import netCDF4 as NET

        if paramChanged(parameters[0]):
            try:
                if parameters[0].value:
                    fieldList = []
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    analysisPrefix = ['EMERGING_', 'OUTLIER_', '_ESTIMATED']
                    if isPanel(dataset):
                        vars2Ignore = panelVars2Ignore
                        vars2Ignore.append(dataset.location_id_field)
                        dims = ('time', 'locations')
                    else:
                        vars2Ignore = gridVars2Ignore
                        dims = ('time', 'y', 'x')

                    for var in dataset.variables:
                        if dataset.variables[var].dimensions == dims:
                            if var not in vars2Ignore:
                                if (any(pre in var for pre in analysisPrefix)) == False:
                                    fieldList.append(var)

                    parameters[1].filter.list = fieldList

                    #### Set Time Range ####
                    timeSize = int(dataset.variables['time'].size * .75)
                    parameters[4].filter.list = [1, timeSize]

                    #### Set Shape and Layer Type ####
                    renderLayerFile = setLayerNameFromDataset('Emerging_All', dataset)
                    templateDir = OS.path.join(OS.path.dirname(SYS.path[0]),
                                               "Templates", "Layers")
                    fullRLF = OS.path.join(templateDir, renderLayerFile)
                    parameters[2].symbology = fullRLF
                    dataset.close()
                    del dataset
            except:
                pass
            finally:
                if 'dataset' in locals():
                    dataset.close()

        if paramChanged(parameters[1]):
            varName = parameters[1].value
            if '_ZEROS' in varName or varName == 'COUNT':
                parameters[5].enabled = True
            else:
                parameters[5].enabled = False

                #### Set Empty Time Values ####
        if type(parameters[4].value) != int:
            parameters[4].value = 1

        #### Add Fields ####
        addFields = []

        #### Result Fields ####
        idFieldNames = ["LOCATION", "CATEGORY"]
        idFieldTypes = ["LONG"] * (len(idFieldNames))
        textFieldNames = ["PATTERN"]
        textFieldTypes = ["TEXT"] * (len(textFieldNames))
        percentFieldNames = ["PERC_HOT", "PERC_COLD"]
        trendFieldNames = ["TREND_Z", "TREND_P", "TREND_BIN"]
        sumFieldNames = []
        sumPrefix = ["SUM", "MIN", "MAX", "MEAN", "STD", "MED"]
        if parameters[1].altered:
            for p in sumPrefix:
                sumFieldNames.append(p + "_VALUE")

        #### Calculate How Many Double Type Fields ####
        doubleFieldNum = len(percentFieldNames) + len(trendFieldNames)
        doubleFieldNum += len(sumFieldNames)

        #### Output Field Names and Field Types ####
        fieldNames = idFieldNames + textFieldNames + percentFieldNames
        fieldNames += trendFieldNames + sumFieldNames
        fieldTypes = idFieldTypes + textFieldTypes
        fieldTypes += (["DOUBLE"] * doubleFieldNum)

        #### Append Output Field to Output Feature Class's Schema ####
        for fieldInd, fieldName in enumerate(fieldNames):
            fieldType = fieldTypes[fieldInd]
            newField = ARCPY.Field()
            newField.name = fieldName
            newField.type = fieldType
            addFields.append(newField)
        parameters[2].schema.additionalFields = addFields

        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        import os as OS
        import netCDF4 as NET

        #### Assure Cube is Valid ####
        throwCubeError = False
        if parameters[0].value:
            try:
                cubeStr = parameters[0].value.value
                fileExists = OS.path.isfile(cubeStr)
                dataset = NET.Dataset(cubeStr, keepweakref=True)
                cubeBool = isCube(dataset)
                panelBool = isPanel(dataset)

                if not cubeBool and fileExists:
                    #### Not a Cube ####
                    throwCubeError = True

                if panelBool and not isPro():
                    #### Panel Only For Pro ####
                    parameters[0].setIDMessage("ERROR", 110119)

                if paramChanged(parameters[1]):
                    if parameters[1].value not in dataset.variables:
                        parameters[1].setIDMessage("ERROR", 110024, parameters[1].value)

                dataset.close()

            except:
                #### Not a Cube ####
                if not parameters[0].isInputValueDerived():
                    throwCubeError = True

        if throwCubeError:
            cubeDir, cubeFile = OS.path.split(parameters[0].value.value)
            parameters[0].setIDMessage("ERROR", 110003, cubeFile)

        if paramChanged(parameters[3]):
            if parameters[3].value:
                value = getLinearUnitFloat(parameters[3].value)
                if value <= 0.0:
                    parameters[3].setIDMessage("ERROR", 110045)

        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        ################### Imports ########################
        import sys as SYS
        import os as OS
        import numpy as NUM
        import SSCube as CUBE

        """Retrieves the parameters from the User Interface and executes the
        appropriate commands."""

        #### User Defined Inputs ####
        inputCube = parameters[0].valueAsText
        varName = getTextParameter(parameters, 1)
        outputFC = parameters[2].valueAsText
        distance = parameters[3].valueAsText
        timeOrder = getNumericParameter(parameters, 4)
        backwardOnly = True
        maskFC = parameters[5].valueAsText

        #### Ensure Polygon Mask Only Applies on Appropriate Variables ####
        polyMask = maskFC is not None
        if not ('_ZEROS' in varName or varName == 'COUNT') and polyMask:
            ARCPY.AddIDMessage("ERROR", 583)
            raise SystemExit()

        #### Create Cube Object for Emerging Hot Spot Analysis ####
        cube = CUBE.SSCube(inputCube, 'a')

        #### Get Analysis Mask ####
        analysisMask = cube.getAnalysisMask(varName, maskFC)

        #### Set Neighborhood ####
        cube.setNeighborInfo(distance, timeOrder, analysisMask,
                             includeSelf=True)

        #### Carry out Emerging Hot Spot Analysis ####
        cube.emergingHotSpots(varName, analysisMask=analysisMask)

        #### Generate Emerging Hot/ Cold Feature Class ####
        candidateFields = cube.emergingOutputFields2D(outputFC, varName)
        cube.exportFeatures2D(outputFC, candidateFields)
        cube.close()

        #### Set Shape and Layer Type ####
        renderLayerFile = setLayerNameFromCube('Emerging_All', cube)

        #### Render Results ####
        try:
            templateDir = OS.path.join(OS.path.dirname(SYS.path[0]), "Templates", "Layers")
            fullRLF = OS.path.join(templateDir, renderLayerFile)
            parameters[2].symbology = fullRLF
        except:
            ARCPY.AddIDMessage("WARNING", 973)

        return


class LocalOutlierAnalysis(object):
    """
    Local Moran's I in Space/Time w/ a focus on the outliers.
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
        self.label = "Local Outlier Analysis"
        self.description = "Geoprocessing tool that identifies outliers in space-time point data."
        self.canRunInBackground = False
        self.helpContext = 50000003

    def getParameterInfo(self):
        """Define parameter definitions"""

        isProValue = isPro()

        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="Input Space Time Cube",
                                 name="in_cube",
                                 datatype="DEFile",
                                 parameterType="Required",
                                 direction="Input")
        param0.filter.list = ['nc']

        param1 = ARCPY.Parameter(displayName="Analysis Variable",
                                 name="analysis_variable",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")

        param2 = ARCPY.Parameter(displayName="Output Features",
                                 name="output_features",
                                 datatype="DEFeatureClass",
                                 parameterType="Required",
                                 direction="Output")

        param3 = ARCPY.Parameter(displayName="Neighborhood Distance",
                                 name="neighborhood_distance",
                                 datatype="GPLinearUnit",
                                 parameterType="Optional",
                                 direction="Input")
        if isProValue:
            param3.filter.list = supportDist

        param4 = ARCPY.Parameter(displayName="Neighborhood Time Step",
                                 name="neighborhood_time_step",
                                 datatype="GPLong",
                                 parameterType="Optional",
                                 direction="Input")
        param4.filter.type = "Range"
        param4.filter.list = [1, 10]
        param4.value = 1

        param5 = ARCPY.Parameter(displayName="Number of Permutations",
                                 name="number_of_permutations",
                                 datatype="GPLong",
                                 parameterType="Optional",
                                 direction="Input")
        param5.filter.type = "Value List"
        param5.filter.list = [0, 99, 199, 499, 999, 9999]
        param5.value = 499

        param6 = ARCPY.Parameter(displayName="Polygon Analysis Mask",
                                 name="polygon_mask",
                                 datatype="GPFeatureLayer",
                                 parameterType="Optional",
                                 direction="Input")
        param6.filter.list = ["Polygon"]

        #### Initialize Output Schema ####
        param2.parameterDependencies = [param0.name]
        param2.schema.featureTypeRule = "AsSpecified"
        param2.schema.featureType = "Simple"
        param2.schema.geometryTypeRule = "AsSpecified"
        param2.schema.geometryType = "Polygon"
        param2.schema.fieldsRule = "None"

        #### Pack Parameters ####
        params = [param0, param1, param2, param3, param4, param5, param6]

        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        import os as OS
        import sys as SYS
        import netCDF4 as NET

        vars2Ignore = ['time_step_ID', 'location_ID']
        if paramChanged(parameters[0]):
            try:
                if parameters[0].value:
                    fieldList = []
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    analysisPrefix = ['EMERGING_', 'OUTLIER_', '_ESTIMATED']
                    if isPanel(dataset):
                        vars2Ignore = panelVars2Ignore
                        vars2Ignore.append(dataset.location_id_field)
                        dims = ('time', 'locations')
                    else:
                        vars2Ignore = gridVars2Ignore
                        dims = ('time', 'y', 'x')

                    for var in dataset.variables:
                        if dataset.variables[var].dimensions == dims:
                            if var not in vars2Ignore:
                                if (any(pre in var for pre in analysisPrefix)) == False:
                                    fieldList.append(var)
                    parameters[1].filter.list = fieldList

                    #### Set Time Range ####
                    timeSize = int(dataset.variables['time'].size * .75)
                    parameters[4].filter.list = [1, timeSize]

                    #### Set Shape and Layer Type ####
                    renderLayerFile = setLayerNameFromDataset('LocalOutlier', dataset)
                    templateDir = OS.path.join(OS.path.dirname(SYS.path[0]),
                                               "Templates", "Layers")
                    fullRLF = OS.path.join(templateDir, renderLayerFile)
                    parameters[2].symbology = fullRLF
                    dataset.close()
                    del dataset
            except:
                pass
            finally:
                if 'dataset' in locals():
                    dataset.close()

        if paramChanged(parameters[1]):
            varName = parameters[1].value
            if '_ZEROS' in varName or varName == 'COUNT':
                parameters[6].enabled = True
            else:
                parameters[6].enabled = False

                #### Set Empty Time Values ####
        if type(parameters[4].value) != int:
            parameters[4].value = 1

        #### Add Fields ####
        addFields = []

        #### Result Fields ####
        fieldNames = ["LOCATION"]
        fieldTypes = ["LONG"]
        outLongNames = ["NUM_OUT", "N_LOW_CLS", "N_LOW_OUT",
                        "N_HIGH_CLS", "N_HIGH_OUT"]
        for fieldName in outLongNames:
            fieldNames.append(fieldName)
            fieldTypes.append("LONG")

        outFloatNames = ["PERC_OUT", "P_LOW_CLS", "P_LOW_OUT",
                         "P_HIGH_CLS", "P_HIGH_OUT"]
        for fieldName in outFloatNames:
            fieldNames.append(fieldName)
            fieldTypes.append("DOUBLE")

        fieldNames.append("CO_TYPE")
        fieldTypes.append("LONG")

        #### Append Output Field to Output Feature Class's Schema ####
        for fieldInd, fieldName in enumerate(fieldNames):
            fieldType = fieldTypes[fieldInd]
            newField = ARCPY.Field()
            newField.name = fieldName
            newField.type = fieldType
            addFields.append(newField)
        parameters[2].schema.additionalFields = addFields

        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        import netCDF4 as NET
        import os as OS

        #### Assure Cube is Valid ####
        throwCubeError = False
        if parameters[0].value:
            try:
                cubeStr = parameters[0].value.value
                fileExists = OS.path.isfile(cubeStr)
                dataset = NET.Dataset(cubeStr, keepweakref=True)
                cubeBool = isCube(dataset)
                panelBool = isPanel(dataset)

                if not cubeBool and fileExists:
                    #### Not a Cube ####
                    throwCubeError = True

                if panelBool and not isPro():
                    #### Panel Only For Pro ####
                    parameters[0].setIDMessage("ERROR", 110119)

                if paramChanged(parameters[1]):
                    if parameters[1].value not in dataset.variables:
                        parameters[1].setIDMessage("ERROR", 110024, parameters[1].value)

                dataset.close()

            except:
                #### Not a Cube ####
                if not parameters[0].isInputValueDerived():
                    throwCubeError = True

        if throwCubeError:
            cubeDir, cubeFile = OS.path.split(parameters[0].value.value)
            parameters[0].setIDMessage("ERROR", 110003, cubeFile)

        if paramChanged(parameters[3]):
            if parameters[3].value:
                value = getLinearUnitFloat(parameters[3].value)
                if value <= 0.0:
                    parameters[3].setIDMessage("ERROR", 110045)

        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        ################### Imports ########################
        import sys as SYS
        import os as OS
        import numpy as NUM
        import SSCube as CUBE

        """Retrieves the parameters from the User Interface and executes the
        appropriate commands."""

        #### User Defined Inputs ####
        inputCube = parameters[0].valueAsText
        varName = getTextParameter(parameters, 1)
        outputFC = parameters[2].valueAsText
        distance = parameters[3].valueAsText
        timeOrder = getNumericParameter(parameters, 4)
        permutations = getNumericParameter(parameters, 5)
        if permutations is None:
            permutations = 499
        if timeOrder is None:
            timeOrder = 1
        backwardOnly = True
        maskFC = parameters[6].valueAsText

        #### Ensure Polygon Mask Only Applies on Appropriate Variables ####
        polyMask = maskFC is not None
        if not ('_ZEROS' in varName or varName == 'COUNT') and polyMask:
            ARCPY.AddIDMessage("ERROR", 583)
            raise SystemExit()

        #### Create Cube Object for Local Outlier Analysis ####
        cube = CUBE.SSCube(inputCube, 'a')

        #### Get Analysis Mask ####
        analysisMask = cube.getAnalysisMask(varName, maskFC)

        #### Set Neighborhood ####
        cube.setNeighborInfo(distance, timeOrder, analysisMask)

        #### Carry Out Local Outlier Analysis ####
        cube.clusterOutlier(varName, analysisMask=analysisMask,
                            permutations=permutations)

        #### Generate Local Outlier Analysis Feature Class ####
        candidateFields = cube.clusterOutlierFields2D(outputFC, varName)
        cube.exportFeatures2D(outputFC, candidateFields)
        cube.close()

        #### Set Shape and Layer Type ####
        renderLayerFile = setLayerNameFromCube('LocalOutlier', cube)

        #### Render Results ####
        try:
            templateDir = OS.path.join(OS.path.dirname(SYS.path[0]), "Templates", "Layers")
            fullRLF = OS.path.join(templateDir, renderLayerFile)
            parameters[2].symbology = fullRLF
        except:
            ARCPY.AddIDMessage("WARNING", 973)

        return


class VisualizeSpaceTimeCube2D(object):
    """
    Visualize 2D Space Time Cube.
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
        self.label = "Visualize Space Time Cube in 2D"
        self.description = "Geoprocessing tool that visualizes space-time cube variables in two dimensions."
        self.category = "Utilities"
        self.canRunInBackground = False
        self.helpContext = 50010001

    def getParameterInfo(self):
        """Define parameter definitions"""

        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="Input Space Time Cube",
                                 name="in_cube",
                                 datatype="DEFile",
                                 parameterType="Required",
                                 direction="Input")
        param0.filter.list = ['nc']

        param1 = ARCPY.Parameter(displayName="Cube Variable",
                                 name="cube_variable",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")
        param1.filter.type = "ValueList"

        param2 = ARCPY.Parameter(displayName="Display Theme",
                                 name="display_theme",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")
        param2.filter.type = "ValueList"
        param2.filter.list = ["LOCATIONS_WITH_DATA", "TRENDS",
                              "HOT_AND_COLD_SPOT_TRENDS",
                              "EMERGING_HOT_SPOT_ANALYSIS_RESULTS",
                              "LOCAL_OUTLIER_ANALYSIS_RESULTS",
                              "PERCENTAGE_OF_LOCAL_OUTLIERS",
                              "LOCAL_OUTLIER_IN_MOST_RECENT_TIME_PERIOD",
                              "LOCATIONS_WITHOUT_SPATIAL_NEIGHBORS",
                              "NUMBER_OF_ESTIMATED_BINS",
                              "LOCATIONS_EXCLUDED_FROM_ANALYSIS"]

        param3 = ARCPY.Parameter(displayName="Output Features",
                                 name="output_features",
                                 datatype="DEFeatureClass",
                                 parameterType="Required",
                                 direction="Output")

        #### Initialize Output Schema ####
        param3.parameterDependencies = [param0.name]
        param3.schema.featureTypeRule = "AsSpecified"
        param3.schema.featureType = "Simple"
        param3.schema.geometryTypeRule = "AsSpecified"
        param3.schema.geometryType = "Polygon"
        param3.schema.fieldsRule = "None"

        #### Pack Parameters ####
        params = [param0, param1, param2, param3]

        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        import os as OS
        import sys as SYS
        import netCDF4 as NET

        if paramChanged(parameters[0]):
            if parameters[0].value:
                try:
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    varNames = getCoreCubeVariables(dataset, removeAnalysis=True,
                                                    removeSTD=False)
                    parameters[1].filter.list = varNames
                    dataset.close()
                except:
                    pass

        if parameters[1].altered and parameters[1].value:
            inputVar = parameters[1].value.upper().replace(" ", "_")
            if parameters[0].value:
                try:
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    groupList = getGroupList2D(dataset, inputVar)
                    parameters[2].filter.list = groupList
                    dataset.close()
                except:
                    pass

        addFields = []
        fieldNames = ["LOCATION"]
        fieldTypes = ["LONG"]
        sumFields = ["SUM_VALUE", "MIN_VALUE", "MAX_VALUE",
                     "MEAN_VALUE", "STD_VALUE", "MED_VALUE"]

        if paramChanged(parameters[2]):
            try:
                inputDisplay = parameters[2].value
                if inputDisplay:
                    parameters[2].value = inputDisplay = inputDisplay.upper().replace(" ", "_")
                    if inputDisplay == "LOCATIONS_WITH_DATA":
                        fieldNames.append("LOC_W_DATA")
                        fieldTypes.append("LONG")
                        renderLayerFile = "LocationsWithData"

                    elif inputDisplay == "LOCATIONS_EXCLUDED_FROM_ANALYSIS":
                        fieldNames.append("EXCLUDED")
                        fieldTypes.append("LONG")
                        renderLayerFile = "LocationsExcluded"

                    elif inputDisplay == "NUMBER_OF_ESTIMATED_BINS":
                        fieldNames += ["SUM_EST", "PERC_EST"]
                        fieldTypes += ["DOUBLE", "DOUBLE"]
                        renderLayerFile = "NumberEstimatedBins"

                    elif inputDisplay == "EMERGING_HOT_SPOT_ANALYSIS_RESULTS":
                        fieldNames.append("CATEGORY")
                        fieldTypes.append("LONG")
                        fieldNames.append("PATTERN")
                        fieldTypes.append("TEXT")
                        fieldNames += ["PERC_HOT", "PERC_COLD", "TREND_Z",
                                       "TREND_P", "TREND_BIN"]
                        fieldTypes += ["DOUBLE"] * 5
                        fieldNames += sumFields
                        fieldTypes += ["DOUBLE"] * 6
                        renderLayerFile = 'Emerging_All'

                    elif inputDisplay in localOutlierTypes:
                        fieldNames += ["NUM_OUT", "PERC_OUT",
                                       "N_LOW_CLS", "P_LOW_CLS",
                                       "N_LOW_OUT", "P_LOW_OUT",
                                       "N_HIGH_CLS", "P_HIGH_CLS",
                                       "N_HIGH_OUT", "P_HIGH_OUT",
                                       "NO_SP_NBR", "OUT_R_TIME",
                                       "CO_TYPE"]
                        fieldTypes += ["LONG", "DOUBLE",
                                       "LONG", "DOUBLE",
                                       "LONG", "DOUBLE",
                                       "LONG", "DOUBLE",
                                       "LONG", "DOUBLE",
                                       "LONG", "TEXT",
                                       "TEXT"]
                        fieldNames += sumFields
                        fieldTypes += ["DOUBLE"] * 6
                        renderKey = localOutlierTypes.index(inputDisplay)
                        renderLayerFile = localOutlierFiles[renderKey]

                    elif inputDisplay == "TRENDS":
                        fieldNames += ["TREND_Z", "TREND_P", "TREND_BIN"]
                        fieldTypes += ["DOUBLE"] * 3
                        renderLayerFile = 'Trends'

                    elif inputDisplay == "HOT_AND_COLD_SPOT_TRENDS":
                        fieldNames += ["TREND_Z", "TREND_P", "TREND_BIN"]
                        fieldTypes += ["DOUBLE"] * 3
                        renderLayerFile = 'HotAndColdSpotTrends'

                    else:
                        # TODO: Confirm tool behavior
                        if parameters[0].value:
                            try:
                                dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                                inputVar = parameters[1].value.upper().replace(" ", "_")
                                if dataset.variables[inputVar].dtype == 'float64':
                                    sumFieldNames.append(inputVar)
                                else:
                                    idFieldNames.append(inputVar)
                                dataset.close()
                            except:
                                pass
                        renderLayerFile = 'LocationsWithData'

                    #### Set Shape and Layer Type ####
                    if parameters[0].value:
                        try:
                            dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                            renderLayerFile = setLayerNameFromDataset(renderLayerFile, dataset)
                            templateDir = OS.path.join(OS.path.dirname(SYS.path[0]),
                                                       "Templates", "Layers")
                            fullRLF = OS.path.join(templateDir, renderLayerFile)
                            parameters[3].symbology = fullRLF
                            dataset.close()
                        except:
                            pass
            except:
                pass

        #### Append Output Field to Output Feature Class's Schema ####
        for fieldInd, fieldName in enumerate(fieldNames):
            fieldType = fieldTypes[fieldInd]
            newField = ARCPY.Field()
            newField.name = fieldName
            newField.type = fieldType
            addFields.append(newField)
        parameters[3].schema.additionalFields = addFields

        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        import os as OS
        import netCDF4 as NET

        #### Assure Cube is Valid ####
        throwCubeError = False
        if parameters[0].value:
            try:
                cubeStr = parameters[0].value.value
                fileExists = OS.path.isfile(cubeStr)
                dataset = NET.Dataset(cubeStr, keepweakref=True)
                cubeBool = isCube(dataset)
                panelBool = isPanel(dataset)

                if not cubeBool and fileExists:
                    #### Not a Cube ####
                    throwCubeError = True

                if panelBool and not isPro():
                    #### Panel Only For Pro ####
                    parameters[0].setIDMessage("ERROR", 110119)

                if paramChanged(parameters[1]):
                    if parameters[1].value not in dataset.variables:
                        parameters[1].setIDMessage("ERROR", 110024, parameters[1].value)

                dataset.close()

            except:
                #### Not a Cube ####
                if not parameters[0].isInputValueDerived():
                    throwCubeError = True

        if throwCubeError:
            cubeDir, cubeFile = OS.path.split(parameters[0].value.value)
            parameters[0].setIDMessage("ERROR", 110003, cubeFile)

        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        import arcpy as ARCPY
        import SSCube as CUBE
        import os as OS
        import sys as SYS

        inputCube = parameters[0].valueAsText
        inputVar = getTextParameter(parameters, 1)
        inputDisplay = getTextParameter(parameters, 2)
        outputFC = parameters[3].valueAsText

        cube = CUBE.SSCube(inputCube)

        #### Create Output Candidate Fields ####
        if inputDisplay == "LOCATIONS_WITH_DATA":
            candidateFields = cube.locationsWithData2D(outputFC, inputVar)
            renderLayerFile = "LocationsWithData"

        elif inputDisplay == "LOCATIONS_EXCLUDED_FROM_ANALYSIS":
            candidateFields = cube.excludedLocations2D(outputFC, inputVar)
            renderLayerFile = "LocationsExcluded"

        elif inputDisplay == "NUMBER_OF_ESTIMATED_BINS":
            candidateFields = cube.estimatedBins2D(outputFC, inputVar)
            renderLayerFile = "NumberEstimatedBins"

        elif inputDisplay == "EMERGING_HOT_SPOT_ANALYSIS_RESULTS":
            candidateFields = cube.emergingOutputFields2D(outputFC, inputVar)
            renderLayerFile = 'Emerging_All'

        elif inputDisplay in localOutlierTypes:
            candidateFields = cube.clusterOutlierFields2D(outputFC, inputVar)
            renderKey = localOutlierTypes.index(inputDisplay)
            renderLayerFile = localOutlierFiles[renderKey]

        elif inputDisplay == "HOT_AND_COLD_SPOT_TRENDS":
            candidateFields = cube.hotSpotTrendFields2D(outputFC, inputVar)
            renderLayerFile = 'HotAndColdSpotTrends'

        elif inputDisplay == "TRENDS":
            candidateFields = cube.trendFields2D(outputFC, inputVar)
            renderLayerFile = 'Trends'
        else:
            candidateFields = cube.varOutputFields2D(outputFC, inputVar)
            renderLayerFile = "LocationsWithData"

        #### Write Output Features and Close Cube ####
        cube.exportFeatures2D(outputFC, candidateFields)
        cube.close()

        #### Set Shape and Layer Type ####
        renderLayerFile = setLayerNameFromCube(renderLayerFile, cube)

        #### Render Results ####
        try:
            templateDir = OS.path.join(OS.path.dirname(SYS.path[0]), "Templates", "Layers")
            fullRLF = OS.path.join(templateDir, renderLayerFile)
            parameters[3].symbology = fullRLF
        except:
            ARCPY.AddIDMessage("WARNING", 973)

        return


class VisualizeSpaceTimeCube3D(object):
    """
    Visualize 3D Space Time Cube.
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
        self.label = "Visualize Space Time Cube in 3D"
        self.description = "Geoprocessing tool that visualizes space-time cube variables in three dimensions."
        self.category = "Utilities"
        self.canRunInBackground = False
        self.helpContext = 50010002

    def getParameterInfo(self):
        """Define parameter definitions"""

        #### Define Parameters ####
        param0 = ARCPY.Parameter(displayName="Input Space Time Cube",
                                 name="in_cube",
                                 datatype="DEFile",
                                 parameterType="Required",
                                 direction="Input")
        param0.filter.list = ['nc']

        param1 = ARCPY.Parameter(displayName="Cube Variable",
                                 name="cube_variable",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")
        param1.filter.type = "ValueList"

        param2 = ARCPY.Parameter(displayName="Display Theme",
                                 name="display_theme",
                                 datatype="GPString",
                                 parameterType="Required",
                                 direction="Input")
        param2.filter.type = "ValueList"
        param2.filter.list = ["VALUE", "HOT_AND_COLD_SPOT_RESULTS", "LOCAL_OUTLIER_RESULTS", "ESTIMATED_BINS"]

        param3 = ARCPY.Parameter(displayName="Output Features",
                                 name="output_features",
                                 datatype="DEFeatureClass",
                                 parameterType="Required",
                                 direction="Output")

        #### Initialize Output Schema ####
        param3.parameterDependencies = [param0.name]
        param3.schema.featureTypeRule = "AsSpecified"
        param3.schema.featureType = "Simple"
        param3.schema.geometryTypeRule = "AsSpecified"
        param3.schema.geometryType = "Polygon"
        param3.schema.fieldsRule = "None"

        #### Pack Parameters ####
        params = [param0, param1, param2, param3]

        return params

    def isLicensed(self):
        """Set whether tool is licensed to execute."""
        return True

    def updateParameters(self, parameters):
        """Modify the values and properties of parameters before internal
        validation is performed.  This method is called whenever a parameter
        has been changed."""
        import os as OS
        import sys as SYS
        import netCDF4 as NET

        if paramChanged(parameters[0]):
            if parameters[0].value:
                try:
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    varNames = getCoreCubeVariables(dataset, removeAnalysis=True,
                                                    removeSTD=False)
                    parameters[1].filter.list = varNames
                    dataset.close()
                except:
                    pass

        if parameters[1].altered and parameters[1].value:
            inputVar = parameters[1].value.upper().replace(" ", "_")
            if parameters[0].value:
                try:
                    dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                    groupList = getGroupList3D(dataset, inputVar)
                    parameters[2].filter.list = groupList
                    dataset.close()
                except:
                    pass

        addFields = []
        fieldNames = ["LOCATION", "ELEMENT", "TIME_STEP"]
        fieldTypes = ["LONG"] * 3
        fieldNames.append("DATE_TIME")
        fieldTypes.append("DATE")
        fieldNames.append("TIME_EXAG")
        fieldTypes.append("DOUBLE")

        if parameters[0].value:
            try:
                dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                isHex = isHexagonCube(dataset)
                dataset.close()
            except:
                isHex = False
        else:
            isHex = False

        if paramChanged(parameters[2]):
            try:
                inputDisplay = parameters[2].value
                if inputDisplay:
                    parameters[2].value = inputDisplay = inputDisplay.upper().replace(" ", "_")
                    if inputDisplay == "ESTIMATED_BINS":
                        fieldNames.append("ESTIMATED")
                        fieldTypes.append("LONG")
                        renderLayerFile = 'EstimatedBins_3D'

                    elif inputDisplay == "HOT_AND_COLD_SPOT_RESULTS":
                        fieldNames += ["HS_ZSCORE", "HS_PVALUE", "HS_BIN"]
                        fieldTypes += ["DOUBLE"] * 3
                        renderLayerFile = 'HotAndColdSpotResults_3D'

                    elif inputDisplay == "LOCAL_OUTLIER_RESULTS":
                        fieldNames += ["CO_INDEX", "CO_PVALUE", "CO_TYPE"]
                        fieldTypes += ["DOUBLE"] * 3
                        renderLayerFile = 'ClusterOutlier_3D'

                    else:
                        if parameters[0].value:
                            try:
                                dataset = NET.Dataset(parameters[0].value.value, keepweakref=True)
                                inputVar = parameters[1].value.upper().replace(" ", "_")
                                fieldNames.append("VALUE")
                                if dataset.variables[inputVar].dtype == 'float64':
                                    fieldTypes.append("DOUBLE")
                                else:
                                    fieldTypes.append("LONG")
                                dataset.close()
                            except:
                                pass
                        renderLayerFile = 'Value_3D'

                    if isHex:
                        renderLayerFile = renderLayerFile.replace("_3D", "_Hex_3D")

                    if isPro():
                        fileExt = '.lyrx'
                    else:
                        fileExt = '.lyr'
                    renderLayerFile += fileExt
                    templateDir = OS.path.join(OS.path.dirname(SYS.path[0]), "Templates", "Layers")
                    fullRLF = OS.path.join(templateDir, renderLayerFile)
                    parameters[3].symbology = fullRLF
            except:
                pass

        #### Append Output Field to Output Feature Class's Schema ####
        for fieldInd, fieldName in enumerate(fieldNames):
            fieldType = fieldTypes[fieldInd]
            newField = ARCPY.Field()
            newField.name = fieldName
            newField.type = fieldType
            addFields.append(newField)
        parameters[3].schema.additionalFields = addFields

        return

    def updateMessages(self, parameters):
        """Modify the messages created by internal validation for each tool
        parameter.  This method is called after internal validation."""
        import os as OS
        import netCDF4 as NET

        #### Assure Cube is Valid ####
        throwCubeError = False
        if parameters[0].value:
            try:
                cubeStr = parameters[0].value.value
                fileExists = OS.path.isfile(cubeStr)
                dataset = NET.Dataset(cubeStr, keepweakref=True)
                cubeBool = isCube(dataset)
                panelBool = isPanel(dataset)

                if not cubeBool and fileExists:
                    #### Not a Cube ####
                    throwCubeError = True

                if panelBool and not isPro():
                    #### Panel Only For Pro ####
                    parameters[0].setIDMessage("ERROR", 110119)

                if paramChanged(parameters[1]):
                    if parameters[1].value not in dataset.variables:
                        parameters[1].setIDMessage("ERROR", 110024, parameters[1].value)

                dataset.close()

            except:
                #### Not a Cube ####
                if not parameters[0].isInputValueDerived():
                    throwCubeError = True

        if throwCubeError:
            cubeDir, cubeFile = OS.path.split(parameters[0].value.value)
            parameters[0].setIDMessage("ERROR", 110003, cubeFile)

        return

    def execute(self, parameters, messages):
        """The source code of the tool."""
        import arcpy as ARCPY
        import SSCube as CUBE
        import os as OS
        import sys as SYS

        inputCube = parameters[0].valueAsText
        inputVar = getTextParameter(parameters, 1)
        inputDisplay = getTextParameter(parameters, 2)
        outputFC = parameters[3].valueAsText

        cube = CUBE.SSCube(inputCube)

        #### Create Output Candidate Fields ####
        if inputDisplay == "ESTIMATED_BINS":
            candidateFields = cube.estimatedBins3D(outputFC, inputVar)
            renderLayerFile = "EstimatedBins_3D"
            chartField = "ESTIMATED"
            chartFieldTitle = "Estimated Bins"

        elif inputDisplay == "HOT_AND_COLD_SPOT_RESULTS":
            candidateFields = cube.hotSpotResults3D(outputFC, inputVar)
            renderLayerFile = 'HotAndColdSpotResults_3D'
            chartField = "HS_ZSCORE"
            chartFieldTitle = "z-score"

        elif inputDisplay == "LOCAL_OUTLIER_RESULTS":
            candidateFields = cube.localOutlierResults3D(outputFC, inputVar)
            renderLayerFile = 'ClusterOutlier_3D'
            chartField = "VALUE"
            chartFieldTitle = "Value"

        else:
            candidateFields = cube.varOutputFields3D(outputFC, inputVar)
            renderLayerFile = "Value_3D"
            chartField = "VALUE"
            chartFieldTitle = "Value"

        #### Write Output Features and Close Cube ####
        cube.exportFeatures3D(outputFC, candidateFields)
        cube.close()

        #### Render Results ####
        try:
            #### Warning is Not in Globe or Pro ####
            arcExe = OS.path.basename(SYS.executable)
            isDesktop = OS.path.splitext(arcExe)[0].upper() == "ARCMAP"
            if isDesktop:
                ARCPY.AddIDMessage("WARNING", 110065)

            if isPro():
                fileExt = '.lyrx'
            else:
                fileExt = '.lyr'
            if cube.isHexagon:
                renderLayerFile = renderLayerFile.replace("_3D", "_Hex_3D")
            renderLayerFile += fileExt
            templateDir = OS.path.join(OS.path.dirname(SYS.path[0]), "Templates", "Layers")
            fullRLF = OS.path.join(templateDir, renderLayerFile)
            parameters[3].symbology = fullRLF
        except:
            ARCPY.AddIDMessage("WARNING", 973)

        #### Set Chart Output ####
        if isPro():
            chart = ARCPY.Chart("Visualize in 3D Time-Series Chart")
            chart.type = "line"
            chart.title = "Visualize in 3D Time-Series Chart"

            #### Assign Y Axis Field ####
            chart.yAxis.field = chartField
            chart.yAxis.title = chartFieldTitle

            #### Assign X Axis Field ####
            if cube.isStartTime:
                chart.xAxis.field = "START_DATE"
                chart.xAxis.title = "Start Date"
            else:
                chart.xAxis.field = "END_DATE"
                chart.xAxis.title = "End Date"

            chart.xAxis.sort = chart.xAxis.field

            #### Set Time Agg Properties ####
            chart.line.aggregation = "MEAN"
            chart.line.timeIntervalUnits = cube.timeUnit
            chart.line.timeIntervalSize = float(cube.timeSize)

            parameters[3].charts = [chart]

        return
