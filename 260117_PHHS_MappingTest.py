from controller import Robot, Motor, DistanceSensor, Camera, Emitter, GPS, Lidar, InertialUnit
import struct
import numpy as np
import cv2 as cv
import pathlib
from pathlib import Path
pathlib.PosixPath = pathlib.WindowsPath
from typing import Tuple, Literal
import torch
import sys
import time
import math


np.set_printoptions(threshold=sys.maxsize)

timeStep = 32  # Set the time step for the simulation
max_velocity = 6.28  # Set a maximum velocity time constant

# Make robot controller instance
robot = Robot()
colour_sensor = robot.getDevice("CS")
colour_sensor.enable(timeStep)
Ca1 = robot.getDevice("Ca1")
Ca1.enable(timeStep)
Ca2 = robot.getDevice("Ca2")
Ca2.enable(timeStep)
gps = robot.getDevice("gps")
gps.enable(timeStep)

'''
Every component on the robot is initialised through robot.getDevice("name") 
If the "name" does not register well, check the custom_robot.proto file in the /games/protos folder
There you will find the configuration for the robot includimg each component name
'''

# Define the wheels
wheel1 = robot.getDevice("wheel1 motor")  # Create an object to control the left wheel
wheel2 = robot.getDevice("wheel2 motor")  # Create an object to control the right wheel

# Set the wheels to have infinite rotation
wheel1.setPosition(float("inf"))
wheel2.setPosition(float("inf"))

# Define distance sensors

s1 = robot.getDevice("d2")  # Front distance sensor
s2 = robot.getDevice("d1")
s3 = robot.getDevice("d3")
s4 = robot.getDevice("distance sensor4")
s5 = robot.getDevice("distance sensor5")
'''
The names ps0, ps1, etc corresponds to the distance sensors located on the e-puck robot. 
When you create your custom robot the names should change to "distance sensor1", "distance sensor2", etc
The custom_robot.proto file should be refered for any such differences. 
'''

# Enable distance sensors N.B.: This needs to be done for every sensor

s1.enable(timeStep)
s2.enable(timeStep)
s3.enable(timeStep)
s4.enable(timeStep)
s5.enable(timeStep)

lidar = Lidar('lidar')
lidar.enable(timeStep)
lidar.enablePointCloud()

inertial_unit = InertialUnit('inertial_unit') #방향 알려주는 용도? roll, pitch and yaw angles
inertial_unit.enable(timeStep)

emitter = robot.getDevice("emitter")

model_path = Path("C:/Users/nhyee/OneDrive/바탕 화면/ROBOT/Rescue Simulation/best2.pt").resolve()
model = torch.hub.load('ultralytics/yolov5', 'custom', path=str(model_path), force_reload=True)

# Mini visualiser for the distance sensors on the console
def numToBlock(num):
    if num > 0.7:
        return '▁'
    elif num > 0.6:
        return '▂'
    elif num > 0.5:
        return '▃'
    elif num > 0.4:
        return '▄'
    elif num > 0.3:
        return '▅'
    elif num > 0.2:
        return '▆'
    elif num > 0.1:
        return '▇'
    elif num > 0:
        return '█'


def detectVisualSimple(image_data, camera):
    print(type(image_data))
    coords_list = []
    img = np.array(np.frombuffer(image_data, np.uint8).reshape((camera.getHeight(), camera.getWidth(), 4)))
    img[:, :, 2] = np.zeros([img.shape[0], img.shape[1]])

    # convert from BGR to HSV color space
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # apply threshold
    thresh = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)[1]

    # draw all contours in green and accepted ones in red
    contours, h = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        if cv2.contourArea(c) > 1000:
            coords = list(c[0][0])
            coords_list.append(coords)
            # print("Victim at x="+str(coords[0])+" y="+str(coords[1]))


def delay(ms):
    initTime = robot.getTime()
    while robot.step(timeStep) != -1:
        if (robot.getTime() - initTime) * 1000.0 > ms:
            break

def checkVic1(img):
    img = np.frombuffer(img, np.uint8).reshape((Ca1.getHeight(), Ca1.getWidth(), 4))  # Convert img to RGBA format (for OpenCV)
    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY) # Grayscale image
    img, thresh = cv.threshold(img, 80, 255, cv.THRESH_BINARY_INV) # Inverse threshold image (0-80 -> white; 80-255 -> black)
    contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE) # Find all shapes within thresholded image
    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)   # Find width and height of contour
        contArea = cv.contourArea(cnt)   # Area covered by the shape
        ratio = w / h    # Calculate width to height ratio of contour
        # if the contour area and width to height ratio are within certain ranges
        if contArea > 300 and contArea < 1000 and ratio > 0.65 and ratio < 0.95:
            return True
    return False

def checkVic3(img):
    img = np.frombuffer(img, np.uint8).reshape((Ca2.getHeight(), Ca2.getWidth(), 4))  # Convert img to RGBA format (for OpenCV)
    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY) # Grayscale image
    img, thresh = cv.threshold(img, 80, 255, cv.THRESH_BINARY_INV) # Inverse threshold image (0-80 -> white; 80-255 -> black)
    contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE) # Find all shapes within thresholded image
    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)   # Find width and height of contour
        contArea = cv.contourArea(cnt)   # Area covered by the shape
        ratio = w / h    # Calculate width to height ratio of contour
        # if the contour area and width to height ratio are within certain ranges
        if contArea > 300 and contArea < 1000 and ratio > 0.65 and ratio < 0.95:
            return True
    return False

def report(victimType):
    # Struct package to be sent to supervisor to report victim/hazard
    # First four bytes store robot's x coordinate
    # Second four bytes store robot's z coordinate
    # Last byte stores type of victim
    #     Victims: H, S, U, T
    #     Hazards: F, P, C, O
    wheel1.setVelocity(0)   # Stop for 1 second
    wheel2.setVelocity(0)
    delay(1300)
    victimType = bytes(victimType, "utf-8")    # Convert victimType to character for struct.pack
    posX = int(gps.getValues()[0] * 100)    # Convert from cm to m
    posZ = int(gps.getValues()[2] * 100)
    message = struct.pack("i i c", posX, posZ, victimType)
    emitter.send(message)
    robot.step(timeStep)
    print("emitter sand massage"+str(victimType))

def Find_and_Reprot_Victim(): 
    # if sees victim, report it
    img1 = Ca1.getImage()
    if checkVic1(img1):
        img1 = np.frombuffer(img1, np.uint8).reshape((Ca1.getHeight(), Ca1.getWidth(), 4))
        results = model(img1)
        detections = results.pandas().xyxy[0]
        blocked = False
        if len(detections.index) > 0:

            print(detections)
            if detections['confidence'][0] > 0.73:
                if detections['name'][0] == 'C': 
                    print('report C')
                    report('C')
                elif detections['name'][0] == 'F': 
                    print('report F')
                    report('F')
                elif detections['name'][0] == 'O': 
                    print('report O')
                    report('O')
                elif detections['name'][0] == 'P': 
                    print('report P')
                    report('P')
                elif detections['name'][0] == 'H': 
                    print('report H')
                    report('H')
                elif detections['name'][0] == 'S': 
                    print('report S')
                    report('S')
                elif detections['name'][0] == 'U': 
                    print('report U')
                    report('U')
                else:
                    pass
    img2 = Ca2.getImage()
    if checkVic1(img2):
        img2 = np.frombuffer(img2, np.uint8).reshape((Ca2.getHeight(), Ca2.getWidth(), 4))
        results = model(img2)
        detections = results.pandas().xyxy[0]
        blocked = False
        if len(detections.index) > 0:
            print(detections)
            if detections['confidence'][0] > 0.73:
                if detections['name'][0] == 'C': 
                    print('report C')
                    report('C')
                elif detections['name'][0] == 'F': 
                    print('report F')
                    report('F')
                elif detections['name'][0] == 'O': 
                    print('report O')
                    report('O')
                elif detections['name'][0] == 'P': 
                    print('report P')
                    report('P')
                elif detections['name'][0] == 'H': 
                    print('report H')
                    report('H')
                elif detections['name'][0] == 'S': 
                    print('report S')
                    report('S')
                elif detections['name'][0] == 'U': 
                    print('report U')
                    report('U')
                else:
                    pass

#방향센서는 라디안 단위 각도를 변환하나봐 받아와서 도 단위로 바꿔주는 함수 from Dubrovnik.py 
def getAngle() -> float:
    """
    Gets the current angle in radiants and converts it to normal degrees(0 is north and goes clockwise)

    @return: The direction you're looking at in degrees
    """
    angle = (inertial_unit.getRollPitchYaw()[2] * 180 / math.pi + 360) % 360
    if angle > 180:
        angle = 360 - angle
    else:
        angle = -angle
    return angle % 360

thresh = 0

blocked = False
blocked_start_time = -1
stop_duration = -1

List1 = []
List2 = []
Front = False
Left = False
Right = False
countCrossroadsNumber = int(0)
countMovementsNumber = int(0)
DeadEnd = False
savingTime = 1000000000

startX = gps.getValues()[0]
startZ = gps.getValues()[2]
a = 0.003
Stime = 0
_LIDAR_LAYER = 2

cell = [
    [0,0,0,0,0],  # 90도 45도 63도(27도)
    [0,0,0,0,0],
    [0,0,0,0,0],
    [0,0,0,0,0],
    [0,0,0,0,0]
]


LIDAR_THRESHOLD = 0.12

Lidar_Limit = {
    'right': LIDAR_THRESHOLD, 
    'half': math.sqrt(2)*LIDAR_THRESHOLD, 
    'hh': math.sqrt(3)/2*LIDAR_THRESHOLD}

speed1 =0
speed2 =0


def find_nearest(array, value):
    # 각 요소와 value의 차이(abs)가 가장 작은 요소를 반환
    return min(array, key=lambda x: abs(x - value))

mvmt_angles = [0,90,180,270, 360]

# 각도 정렬
def alignAngle(target_angle):
    global curr_angle
    
    # 허용 오차=
    tolerance = 1.5

    while True:
        curr_angle = getAngle()
        error = target_angle - curr_angle
        # 정규화~
        error = (error + 180) % 360 - 180
    
        if abs(error) < tolerance:
            break
        
        if error > 0:
            s1 = -max_velocity
            s2 = max_velocity
        else:
            s1 = max_velocity
            s2 = -max_velocity
        print(f"curr_angle: {curr_angle} target_angle: {target_angle} error: {error}")
            
        wheel1.setVelocity(s1)
        wheel2.setVelocity(s2)
        delay(0.001)
    print(f"completed!  curr_angle: {curr_angle} target_angle: {target_angle} error: {error}")
    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    delay(5)

# 입력 각도만큼 회전) +가 시계방향 -가 반시계방향
def turn_relative(target_angle:Literal[90, 180, 270, -90, -180, -270]):
    global curr_angle
    
    initial_angle = getAngle()
    prev_angle = initial_angle
    accumulated_angle = 0
    tolerance = 1.0

    if target_angle > 0:
        s1 = -max_velocity
        s2 = max_velocity
    else:
        s1 = max_velocity
        s2 = -max_velocity
        
    wheel1.setVelocity(s1)
    wheel2.setVelocity(s2)

    print(f"Start Turn: {target_angle} deg")

    while abs(accumulated_angle) < abs(target_angle) - tolerance:
        curr_angle = getAngle()
        
        delta = curr_angle - prev_angle
        
        # 정규화
        if delta > 180:
            delta -= 360
        elif delta < -180:
            delta += 360
            
        # 변화량을 누적
        accumulated_angle += delta
        prev_angle = curr_angle
        
        print(f"Acc: {accumulated_angle:.2f} / Target: {target_angle}")
        
        delay(0.01)

    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    print(f"Turn Complete. Moved: {accumulated_angle:.2f}")
    delay(1)
    best_target = find_nearest(mvmt_angles, getAngle())
    alignAngle(best_target)

# 특정 각도의 라이다 값 반환
def getLidarValue(angle: int) -> float:
    global curr_cloud

    if curr_cloud is None:
        return float('inf')

    index_central_ray = round((angle % 360) * 1.422) - 1  # Multiply by the ratio 512 / 360
    # Get the 3 rays around that angle
    rays = [
        curr_cloud[(index_central_ray - 1) % 512],
        curr_cloud[index_central_ray % 512],
        curr_cloud[(index_central_ray + 1) % 512]
    ]
    average = sum(rays) / 3
    standard_deviation = math.sqrt(((rays[0] - average) ** 2 + (rays[1] - average) ** 2 + (rays[2] - average) ** 2) / 3)

    if standard_deviation >= 0.02:
        avg_left = (rays[0] + rays[1]) / 2
        sd_left = math.sqrt(((rays[0] - avg_left) ** 2 + (rays[1] - avg_left) ** 2) / 2)

        avg_right = (rays[1] + rays[2]) / 2
        sd_right = math.sqrt(((rays[1] - avg_right) ** 2 + (rays[2] - avg_right) ** 2) / 2)

        if sd_left >= 0.02 and sd_right >= 0.02:
            return min(rays)
        elif sd_left < 0.02 and sd_right < 0.02:
            return average
        else:
            if sd_left < 0.02:
                return min(avg_left, rays[2])

            if sd_right < 0.02:
                return min(rays[0], avg_right)

    return average 

# 라이다 활용 벽 체크
def checkwall(angle: int, limit_index:Literal['right', 'half', 'hh']):
    # 해당 각도의 라이다 값이 그 각도에 해당하는 한계값보다 작으면 벽이라고 판정 
    if getLidarValue(angle) <= Lidar_Limit[limit_index] + 0.01:
        return _WALL
    else: return _UNDEFINED

# 현재 각도 활용 라이다 정보 회전
def rotate_LidarValue():
    global curr_cloud, curr_angle

    index_ray = int(round(((360-curr_angle) % 360) * (512.0/360.0))) % 512  # Multiply by the ratio 512 / 360
    return curr_cloud[index_ray:] + curr_cloud[:index_ray]

prev_coords = [None,None]

# 좌표 맞추기... 
def getNormalizedCoords(x, z):
    global prev_coords
    if prev_coords[0] == None:
        prev_coods = x, z
    return (x - prev_coords[0])*10, (z - prev_coords[1])*10

_UNDEFINED = -1
_WALL = 1
# 바닥이나 토큰 코드 추가

_ICONS = {
    -1: "?",      # _UNDEFINED
    0: " ",       
    1: "█",       # _WALL
    }

class Cell:
    def __init__(self, explored=False, c_t= 0, center=_UNDEFINED, 
                 cc=_UNDEFINED, cf=_UNDEFINED, cr=_UNDEFINED, cb=_UNDEFINED, cl=_UNDEFINED,
                 dsf=_UNDEFINED, dsr=_UNDEFINED, dsb=_UNDEFINED, dsl=_UNDEFINED,
                 ds0=_UNDEFINED, ds1=_UNDEFINED, ds2=_UNDEFINED, ds3=_UNDEFINED,
                 ds4=_UNDEFINED, ds5=_UNDEFINED, ds6=_UNDEFINED, ds7=_UNDEFINED,
                 fr=_UNDEFINED, br=_UNDEFINED, fl=_UNDEFINED, bl=_UNDEFINED):
        
        
     self.cell = [
            [fl, ds0, dsf, ds1, fr],
            [ds7, c_t, cf, c_t, ds2],
            [dsl, cl, cc, cr, dsr],
            [ds6, c_t, cb, c_t, ds3],
            [bl, ds5, dsb, ds4, br]
        ]
     self.explored = explored
     self.center = center 
    def get_rotated_cell(self, angle):
        times = (angle // 90)%4

        res = [row[:] for row in self.cell]
        
        # 회전
        for _ in range(times):
            res = [list(row)[::-1] for row in zip(*res)]
            
        return res
    

class GridMap:
    def __init__(self, n, m):
        self.width = 2 * n - 1
        self.height = 2 * m - 1 
        self.center_x = n - 1
        self.center_z = m - 1
            
        #2차원 배열 
        self.grid = [[Cell() for _ in range(self.height)] for _ in range(self.width)]

    def get_cell(self, r_coords):
        ix = int(round(r_coords[0])) + self.center_x
        iz = int(round(r_coords[1])) + self.center_z
        
        if 0 <= ix < self.width and 0 <= iz < self.height:
            return self.grid[ix][iz]
        return None
    
    def display(self):

        for z in range(self.height -1, -1, -1):
            lines =["", "", "", "", ""]
            for x in range(self.width):
                t_cell = self.grid[x][z]

                for r in range(5):
                    dis_str = ""
                    for c in range(5):
                        v = t_cell.cell[r][c]
                        ic = _ICONS.get(v, str(v))
                        dis_str += ic + " "
                    lines[r] += dis_str + "|"
            for line in lines:
                print(line)
            print("-"*(self.width * 10))
    
MyMap = GridMap(3,3)

def UpdateMap():
    global prev_coords, curr_coords
    
    # GridMap에서 Cell 찾기
    cell = MyMap.get_cell(curr_coords)
    
    if cell:
        cell.explored = True 
        # 내부 수정... 

        new_data = [
                    [checkwall(90*4-45, 'half'),checkwall(90*4-27, 'hh'),checkwall(90*0, 'right'),checkwall(90*0+27, 'hh'),checkwall(90*1-45, 'half')],  # 90도 45도 63도(27도)
                    [checkwall(90*3+27, 'hh'),_UNDEFINED,_UNDEFINED,_UNDEFINED,checkwall(90*1-27, 'hh')],
                    [checkwall(90*3, 'right'),_UNDEFINED,_UNDEFINED,_UNDEFINED,checkwall(90*1, 'right')],
                    [checkwall(90*3-27, 'hh'),_UNDEFINED,_UNDEFINED,_UNDEFINED,checkwall(90*1+27, 'hh')],
                    [checkwall(90*3-45, 'half'),checkwall(90*2+27, 'hh'),checkwall(90*2, 'right'),checkwall(90*2-27, 'hh'),checkwall(90*2-45, 'half')]
                ]
        
        # -1이 아닌 값만 기존 cell.cell에 덮어쓰기
        for r in range(5):
            for c in range(5):
                if new_data[r][c] != _UNDEFINED:
                    cell.cell[r][c] = new_data[r][c]
        # 어차피 덮어쓰기라서 조사함 여부는 그냥 냅뒀어요 True로 바꿔주는 것밖에 없어


oneTileCheck = 1
tileCheck_coords = [0, 0]

start = robot.getTime()  # main loop

while robot.step(timeStep) != -1:
    # Display distance values of the sensors
    # For any sensor its readimgs are obtained via the .getValue() funciton.
    s2Value = float(s2.getValue())
    s3Value = float(s3.getValue())
    print(numToBlock(s2Value),numToBlock(s1.getValue()),numToBlock(s3Value))
    
    # This will get the rgb walue
    colour = colour_sensor.getImage()
    r = colour_sensor.imageGetRed(colour, 1, 0, 0)
    g = colour_sensor.imageGetGreen(colour, 1, 0, 0)
    b = colour_sensor.imageGetBlue(colour, 1, 0, 0)
    print("r: " + str(r) + " g: " + str(g) + " b: " + str(b))

    print("Time: "+str(robot.getTime()))

    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    print(f"x: {x} z: {z}")
    print(f"(0, 0) x: {prev_coords[0]} z: {prev_coords[1]}")
    print(f"curr_coords x: {curr_coords[0]} z: {curr_coords[1]}")
    
    curr_angle = getAngle()
    print(f"yaw: {curr_angle}")

    curr_cloud = lidar.range_image[512 * _LIDAR_LAYER:512 * (_LIDAR_LAYER + 1):]
    curr_cloud = rotate_LidarValue() 
    print(f"rotated Lidar Value! len: {len(curr_cloud)}")

    if int(robot.getTime())%20 == 0:
        MyMap.display()

    # 한 타일 이동 확인
    if abs(curr_coords[0] - tileCheck_coords[0]) >=1 or abs(curr_coords[1] - tileCheck_coords[1]) >=1:
        tileCheck_coords = curr_coords
        oneTileCheck = 1


    '''
    주행...
    앞이 비어 있다 < 어떻게 판단할까?
    돌린 셀 정보 + distance sensor 정보 OR 연산
    Y )
        직진
    N )
        왼쪽이 비어있으면 왼쪽, 
        오른쪽이 비어있으면 오른쪽, 
        둘다 아니면 유턴

    '''


    if oneTileCheck==1:
        UpdateMap()
        check_cell = MyMap.get_cell(curr_coords).get_rotated_cell(find_nearest(mvmt_angles, curr_angle))
        if _WALL in check_cell[0][1:4]:
            # 앞 막힘 ->  양 옆 확인
            l_side = [check_cell[r][0] for r in range(1, 4)]
            r_side = [check_cell[r][4] for r in range(1, 4)]
            if not(_WALL in l_side): # 왼쪽 비다
                turn_relative(-90)
            elif not(_WALL in r_side): # 오른쪽 비다
                turn_relative(90)  # 왼쪽으로 회전
            else:
                turn_relative(180) #다 아니면 유턴
        oneTileCheck = 0


    else:
        wheel1.setVelocity(max_velocity)
        wheel2.setVelocity(max_velocity)
        delay(1)



    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    delay(1)

    # Very simple (but also poor) strategy to demonstrate simple motion
    