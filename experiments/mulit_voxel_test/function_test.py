def pixel_to_meter_scale(focal_length, image_sensor_width, image_sensor_height, image_width, image_height):
    # 이미지 센서의 가로 및 세로 픽셀 수
    sensor_width_pixel = image_width
    sensor_height_pixel = image_height

    # 이미지 센서의 가로 및 세로 크기
    sensor_width_meter = image_sensor_width
    sensor_height_meter = image_sensor_height

    # 픽셀당 미터 단위의 가로 및 세로 크기 계산
    pixel_size_width_meter = sensor_width_meter / sensor_width_pixel
    pixel_size_height_meter = sensor_height_meter / sensor_height_pixel

    # 픽셀당 미터 단위의 크기 (평균)
    pixel_size_meter = (pixel_size_width_meter + pixel_size_height_meter) / 2

    return pixel_size_meter

# 내부 파라미터 및 이미지 센서 크기
focal_length = 35  # 초점 길이 (미리 설정되어 있는 값)
image_sensor_width = 22.3  # 이미지 센서의 가로 크기 (미리 설정되어 있는 값)
image_sensor_height = 14.9  # 이미지 센서의 세로 크기 (미리 설정되어 있는 값)
image_width = 1920  # 이미지의 가로 해상도 (미리 설정되어 있는 값)
image_height = 1080  # 이미지의 세로 해상도 (미리 설정되어 있는 값)

# 픽셀당 미터 단위의 크기 계산
pixel_meter_scale = pixel_to_meter_scale(focal_length, image_sensor_width, image_sensor_height, image_width, image_height)

print("픽셀당 미터 단위의 크기:", pixel_meter_scale, "m/pixel")
