import os
import sys
import importlib
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import manager

import threading
from lib.media import MediaLoop

class ModuleChangeHandler(FileSystemEventHandler):
    def __init__(self, modules):
        self.modules = modules
        self.stop_event = threading.Event()
        self.manager_thread = None
        self.last_reload = 0  # Timestamp tracking for debouncing
        
    def start_manager(self):
        """Start/Restart the manager thread"""
        # Stop existing thread if running
        if self.manager_thread and self.manager_thread.is_alive():
            self.stop_event.set()
            self.manager_thread.join()
            
        # Start new thread with fresh module
        self.stop_event.clear()
        self.manager_thread = threading.Thread(
            target=self.modules['manager'].main_loop,
            args=(self.stop_event,),
            daemon=True
        )
        self.manager_thread.start()

    def on_modified(self, event):
        # Ignore non-Python files and throttle rapid changes
        if not event.src_path.endswith(".py"):
            return
            
        file_path = os.path.normpath(event.src_path)
        file_name = os.path.basename(file_path)
        
        # Ignore temporary editor files and __init__.py
        if file_name.startswith(".") or file_name == "__init__.py":
            return
            
        # Check if change is in watched paths
        in_lib = "lib" in file_path
        is_manager = "manager.py" in file_path
        
        if is_manager or in_lib:
            # Debounce rapid successive changes (1 second cooldown)
            now = time.time()
            if now - self.last_reload < 1.0:
                return
                
            self.last_reload = now
            print(f"Reloading modules due to change in {file_name}...")
            
            # Calculate module name from file path
            rel_path = os.path.relpath(file_path, start='/run/host/var/home/enei/Projects/jebes-ui')
            module_name = rel_path[:-3].replace('/', '.')  # Remove .py extension and convert path to module
            
            # Reload changed module if it's loaded
            if module_name in sys.modules:
                try:
                    importlib.reload(sys.modules[module_name])
                    print(f"Successfully reloaded module: {module_name}")
                except Exception as e:
                    print(f"Failed to reload {module_name}: {str(e)}")
            
            # Reload manager and restart
            try:
                self.modules['manager'] = importlib.reload(self.modules['manager'])
                self.start_manager()
            except Exception as e:
                print(f"Manager reload failed: {str(e)}")

modules = {'manager': manager}
# Set up file watcher and start manager
event_handler = ModuleChangeHandler(modules)
event_handler.start_manager()
observer = Observer()
observer.schedule(event_handler, path=".", recursive=True)
observer.start()

print("File watcher started. Watching for changes in effects and lib directories.")

# Start MediaLoop in a separate thread
media_loop = MediaLoop()
media_thread = threading.Thread(target=media_loop)
media_thread.daemon = True
media_thread.start()

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    observer.stop()
observer.join()
