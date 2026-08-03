import carla
import math
import time
import sys

def main():
    try:
        print("Connecting to CARLA...")
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        
        print("⏳ Waiting for the Ego Vehicle to appear... (Keep main_agent.py running!)")
        
        ego_vehicle = None
        
        # LOOP: Keep trying until we find the car
        while True:
            # 1. Get all vehicles currently in the world
            all_vehicles = world.get_actors().filter('vehicle.*')
            
            # 2. Look for the 'ego_vehicle' tag first
            for actor in all_vehicles:
                if actor.attributes.get('role_name') == 'ego_vehicle':
                    ego_vehicle = actor
                    break
            
            # 3. If no tag, just grab the first Tesla
            if not ego_vehicle:
                for actor in all_vehicles:
                    if 'tesla' in actor.type_id:
                        ego_vehicle = actor
                        break
            
            # 4. Did we find it?
            if ego_vehicle:
                print(f"✅ FOUND IT! Tracking Vehicle ID: {ego_vehicle.id}")
                break # Exit the waiting loop
            
            # If not found, wait 1 second and try again
            sys.stdout.write(".")
            sys.stdout.flush()
            time.sleep(1.0)

        # --- Once found, proceed to spawn ---
        
        # 5. Get location
        transform = ego_vehicle.get_transform()
        print(f"\n -> Car Location: x={transform.location.x:.0f}, y={transform.location.y:.0f}")
        
        # 6. Calculate position 15 meters exactly in front
        yaw = math.radians(transform.rotation.yaw)
        new_loc = transform.location
        new_loc.x += 15 * math.cos(yaw)
        new_loc.y += 15 * math.sin(yaw)
        new_loc.z += 1.0
        
        spawn_transform = carla.Transform(new_loc, transform.rotation)

        # 7. Spawn the Obstacle
        bp = world.get_blueprint_library().find('vehicle.mini.cooper_s_2021')
        bp.set_attribute('role_name', 'obstacle') 
        bp.set_attribute('color', '255,0,0') # Red
        
        obstacle = world.spawn_actor(bp, spawn_transform)
        
        # Freeze it so it blocks the road
        obstacle.set_autopilot(False)
        obstacle.set_simulate_physics(True)
        
        print(f"🚀 SUCCESS: Red Mini Cooper spawned in front!")

    except RuntimeError as e:
        print(f"Error: {e}")
    except KeyboardInterrupt:
        print("\nCancelled.")

if __name__ == "__main__":
    main()
