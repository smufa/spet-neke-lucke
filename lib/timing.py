import time

def fps(frameps: int):
    def decorator(func):
        def wrapper(stop_event):
            while not stop_event.is_set():
                start_time = time.perf_counter()
                func()
                delta_time = time.perf_counter() - start_time
                sleep_time = (1/frameps) - delta_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
        return wrapper
    return decorator