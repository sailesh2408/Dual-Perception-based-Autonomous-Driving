import carla
import random
import queue
import time

def setup_simulation():
    # 1. Connect to the Client
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    # 2. Get the World
    world = client.get_world()
    
    # 3. Setup the Blueprint Library
    blueprint_library = world.get_blueprint_library()
    
    # 4. Pick a Vehicle (Tesla Model 3)
    vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
    vehicle_bp.set_attribute('role_name', 'ego_vehicle')

    # 5. Find a Spawn Point
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        print("No spawn points found! Try loading a map first.")
        return None, None, None
        
    spawn_point = random.choice(spawn_points)

    # 6. Spawn the Vehicle
    vehicle = world.spawn_actor(vehicle_bp, spawn_point)
    vehicle.set_autopilot(True) 
    print(f"Spawned Ego Vehicle at: {spawn_point.location}")

    # 7. Setup VLM Camera (RGB)
    cam_bp = blueprint_library.find('sensor.camera.rgb')
    cam_bp.set_attribute('image_size_x', '800')
    cam_bp.set_attribute('image_size_y', '600')
    cam_bp.set_attribute('fov', '90')
    
    # Position: Roof
    spawn_point_cam = carla.Transform(carla.Location(x=1.5, z=2.4)) 
    sensor = world.spawn_actor(cam_bp, spawn_point_cam, attach_to=vehicle)
    
    # 8. Queue for images
    image_queue = queue.Queue()
    sensor.listen(image_queue.put)
    
    return vehicle, sensor, image_queue

if __name__ == "__main__":
    actor_list = []
    try:
        vehicle, sensor, image_queue = setup_simulation()
        if vehicle:
            actor_list.append(vehicle)
            actor_list.append(sensor)
            
            print("Simulation running... Press Ctrl+C to stop.")
            
            frame_count = 0
            while True:
                image = image_queue.get()
                frame_count += 1
                if frame_count % 50 == 0:
                    print(f"Received Frame {frame_count} | Resolution: {image.width}x{image.height}")
            
    except KeyboardInterrupt:
        print("\nStopping simulation...")
    finally:
        print("Cleaning up actors...")
        for actor in actor_list:
            actor.destroy()
        print("Done.")
