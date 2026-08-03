import carla
import math
import time

def main():
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        
        # 1. Find Ego Vehicle
        ego_vehicle = None
        while True:
            actors = world.get_actors().filter('vehicle.*')
            for a in actors:
                if a.attributes.get('role_name') == 'ego_vehicle':
                    ego_vehicle = a
                    break
            if not ego_vehicle and len(actors) > 0:
                 # Fallback: Find the one you are driving (Tesla)
                for a in actors:
                    if 'tesla' in a.type_id:
                        ego_vehicle = a
                        break
            if ego_vehicle: break
            time.sleep(0.5)

        # 2. Calculate Spawn Position (15m directly ahead)
        transform = ego_vehicle.get_transform()
        yaw = math.radians(transform.rotation.yaw)
        
        base_x = transform.location.x + 30 * math.cos(yaw)
        base_y = transform.location.y + 30 * math.sin(yaw)
        
        print(f"Creating Construction Blockade at 15m...")
        
        bp = world.get_blueprint_library().find('static.prop.constructioncone')
        
        # 3. Spawn a Wall of Cones (Cannot be missed)
        # We spawn 3 cones across the lane width
        
        # Center Cone
        world.spawn_actor(bp, carla.Transform(carla.Location(x=base_x, y=base_y, z=0.5)))
        
        # Left Cone (Offset 1.5m left relative to car direction)
        left_x = base_x + 1.5 * math.cos(yaw - math.pi/2)
        left_y = base_y + 1.5 * math.sin(yaw - math.pi/2)
        world.spawn_actor(bp, carla.Transform(carla.Location(x=left_x, y=left_y, z=0.5)))

        # Right Cone (Offset 1.5m right relative to car direction)
        right_x = base_x + 1.5 * math.cos(yaw + math.pi/2)
        right_y = base_y + 1.5 * math.sin(yaw + math.pi/2)
        world.spawn_actor(bp, carla.Transform(carla.Location(x=right_x, y=right_y, z=0.5)))
        
        print("✅ CONSTRUCTION ZONE DEPLOYED.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
