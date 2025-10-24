import os
import time
import json
import uuid
import logging
import threading
import requests
import random
import re
import subprocess
import atexit
import signal
import queue
from pathlib import Path
from typing import Dict, Set, Optional
from dataclasses import dataclass
from udp_bridge_client import UDPBridgeClient, UDPConfig
from mask import GeneticMaskBlender
import cv2

@dataclass
class MothEvent:
    timestamp: float
    event_type: str  # "birth", "death", "mating", "lifespan_extension"
    moth_id: str
    details: dict = None  # Additional event details

@dataclass
class MothInfo:
    moth_id: str
    texture_path: str
    birth_time: float
    directory: str
    prompt: str = ""  # Prompt text from prompt.txt
    is_alive: bool = True
    has_mated: bool = False
    is_dead: bool = False
    mate_history: list = None  # List of mate_ids
    last_mating_time: float = None
    breeding_count: int = 0
    current_lifespan: float = None  # Dynamic lifespan for this moth
    lifespan_extensions: int = 0    # How many times lifespan was extended
    death_time: float = None  # Time when moth died
    death_reason: str = None  # Reason for death
    is_breeding: bool = False  # Whether moth is currently breeding
    breeding_start_time: float = None  # When breeding started
    generation: int = 1  # Generation number (1=original, 2=first offspring, 3=second offspring, etc.)

class MothController:
    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        self.setup_logging()
        
        # Initialize UDP client
        udp_config = UDPConfig(
            host=self.config["udp_client"]["host"],
            send_port=self.config["udp_client"]["send_port"],
            receive_port=self.config["udp_client"]["receive_port"],
            buffer_size=self.config["udp_client"]["buffer_size"],
            timeout=self.config["udp_client"]["timeout"]
        )
        self.udp_client = UDPBridgeClient(udp_config)
        self.udp_client.on_message_received = self._handle_udp_message
        
        # Moth tracking
        self.moths: Dict[str, MothInfo] = {}
        self.monitored_directories: Set[str] = set()
        self.is_running = False
        self.monitor_thread = None
        self.lifecycle_thread = None
        self.breeding_thread = None
        self._stopped = False
        
        # Event tracking for reports
        self.events: list[MothEvent] = []
        self.session_start_time = time.time()
        
        # Create directories - handle Windows paths in WSL
        breeding_dir = self.config["moth_settings"]["breeding_output_dir"]
        if self._is_windows_path(breeding_dir):
            # Convert Windows path to WSL path
            self.breeding_output_dir = self._windows_to_wsl_path(breeding_dir)
        elif not os.path.isabs(breeding_dir):
            # Convert relative path to absolute path
            self.breeding_output_dir = os.path.abspath(breeding_dir)
        else:
            self.breeding_output_dir = breeding_dir
        os.makedirs(self.breeding_output_dir, exist_ok=True)
        
        # Population control settings
        self.min_moths = self.config["moth_settings"]["min_moths"]
        self.max_moths = self.config["moth_settings"]["max_moths"]
        self.lifecycle_check_interval = self.config["moth_settings"]["lifecycle_check_interval"]
        
        # Dynamic lifespan settings
        self.base_lifespan = self.config["moth_settings"]["base_lifespan_seconds"]
        self.min_lifespan = self.config["moth_settings"]["min_lifespan_seconds"]
        self.max_lifespan = self.config["moth_settings"]["max_lifespan_seconds"]
        self.lifespan_adjustment_factor = self.config["moth_settings"]["lifespan_adjustment_factor"]
        
        # Auto breeding settings
        self.auto_breeding_enabled = self.config["moth_settings"]["auto_breeding_enabled"]
        self.breeding_check_interval = self.config["moth_settings"]["breeding_check_interval"]
        self.min_breeding_interval = self.config["moth_settings"]["min_breeding_interval"]
        self.max_breeding_interval = self.config["moth_settings"]["max_breeding_interval"]
        self.min_remaining_lifespan_for_breeding = self.config["moth_settings"]["min_remaining_lifespan_for_breeding"]
        self.allow_multiple_breeding = self.config["moth_settings"]["allow_multiple_breeding"]
        
        # Ollama settings
        self._ollama_requested_enabled = self.config["ollama"]["enabled"]
        self.ollama_enabled = self._ollama_requested_enabled
        self.ollama_host = self.config["ollama"]["host"]
        self.ollama_model = self.config["ollama"]["model"]
        self.ollama_timeout = self.config["ollama"]["timeout"]
        self.ollama_prompt_template = self.config["ollama"]["prompt_template"]
        self.ollama_reconnect_interval = max(
            5, self.config["ollama"].get("reconnect_interval_seconds", 60)
        )
        self._ollama_monitor_stop = threading.Event()
        self._ollama_monitor_thread = None
        
        # Debug mode settings
        self.debug_mode = self.config.get("debug_mode", True)
        monitoring_settings = self.config.get("monitoring", {})
        self.directory_settle_delay = max(
            0.0, float(monitoring_settings.get("generation_delay_seconds", 0.0))
        )
        self.min_generation_interval = max(
            10.0, float(monitoring_settings.get("min_generation_interval_seconds", 10.0))
        )
        self._generation_lock = threading.Lock()
        self._generation_stop = threading.Event()
        self._generation_queue = queue.Queue()
        self._generation_thread: Optional[threading.Thread] = None
        self._last_generation_time = 0.0
        
        # Perform startup self-check
        self._perform_startup_selfcheck()
        self._start_ollama_monitor()
        self._register_exit_handlers()
        
        self.logger.info("Moth Controller initialized")
    
    def _record_event(self, event_type: str, moth_id: str, details: dict = None):
        """Record an event for reporting purposes"""
        event = MothEvent(
            timestamp=time.time(),
            event_type=event_type,
            moth_id=moth_id,
            details=details or {}
        )
        self.events.append(event)
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r', encoding='utf-8-sig') as f:
                return json.load(f)
        except UnicodeDecodeError:
            try:
                with open(config_path, 'r', encoding='gbk') as f:
                    return json.load(f)
            except UnicodeDecodeError:
                with open(config_path, 'r', encoding='latin-1') as f:
                    return json.load(f)
        except FileNotFoundError:
            self.logger.error(f"Config file not found: {config_path}")
            raise
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in config file: {e}")
            raise
    
    def setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config["logging"]["level"].upper())
        log_file = self.config["logging"]["log_file"]
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _perform_startup_selfcheck(self):
        """Perform startup self-check including Ollama connectivity test"""
        self.logger.info("Performing startup self-check...")
        
        # Test Ollama connectivity if enabled
        if self.ollama_enabled:
            self.logger.info("Testing Ollama connectivity...")
            if not self._test_ollama_connection():
                self.logger.error("Ollama connectivity test failed! Disabling Ollama...")
                self._disable_ollama("startup connectivity test failed")
            else:
                self.logger.info("Ollama connectivity test passed")
        else:
            self.logger.info("Ollama is disabled, skipping connectivity test")
        
        # Test UDP client can be created
        try:
            test_message = "test"
            self.logger.info("UDP client configuration validated")
        except Exception as e:
            self.logger.error(f"UDP client configuration error: {e}")
            raise
        
        # Check directories
        if not os.path.exists(self.breeding_output_dir):
            os.makedirs(self.breeding_output_dir, exist_ok=True)
            self.logger.info(f"Created breeding output directory: {self.breeding_output_dir}")
        
        self.logger.info("Startup self-check completed")

    def _register_exit_handlers(self):
        """Ensure shutdown hooks are in place so session报告不会丢失"""
        try:
            atexit.register(self._handle_process_exit)
        except Exception as exc:
            if hasattr(self, "logger"):
                self.logger.warning(f"无法注册退出清理钩子: {exc}")
        
        for signal_name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
            sig = getattr(signal, signal_name, None)
            if sig is None:
                continue
            try:
                signal.signal(sig, self._handle_signal_exit)
            except (ValueError, OSError, AttributeError):
                continue

    def _handle_process_exit(self):
        """atexit 钩子: 进程结束时保存报告"""
        if not getattr(self, "_stopped", False):
            try:
                self.logger.info("检测到进程退出，正在保存会话报告")
            except Exception:
                pass
        self.stop()

    def _handle_signal_exit(self, signum, frame):
        """信号处理: 收到关闭信号时优雅地停止"""
        try:
            self.logger.warning(f"收到退出信号 {signum}，正在安全停止")
        except Exception:
            pass
        self.stop()
        raise SystemExit(0)

    def _start_ollama_monitor(self):
        """Start background monitor that restores Ollama when connectivity returns"""
        if not self._ollama_requested_enabled:
            return
        if self._ollama_monitor_thread and self._ollama_monitor_thread.is_alive():
            return
        self._ollama_monitor_stop.clear()
        self._ollama_monitor_thread = threading.Thread(
            target=self._monitor_ollama_connectivity,
            name="OllamaMonitor",
            daemon=True,
        )
        self._ollama_monitor_thread.start()

    def _monitor_ollama_connectivity(self):
        """Periodically retry Ollama connectivity while integration is disabled"""
        while not self._ollama_monitor_stop.is_set():
            if not self.ollama_enabled and self._ollama_requested_enabled:
                self.logger.debug("Attempting to re-establish Ollama connectivity")
                if self._test_ollama_connection():
                    self.ollama_enabled = True
                    self.logger.info("Ollama connectivity restored; re-enabling integration")
            self._ollama_monitor_stop.wait(self.ollama_reconnect_interval)

    def _disable_ollama(self, reason: str):
        """Disable Ollama integration until the monitor detects a healthy connection"""
        if not self._ollama_requested_enabled:
            return
        if self.ollama_enabled:
            self.ollama_enabled = False
            self.logger.warning(f"Ollama temporarily disabled: {reason}")

    def _start_generation_worker(self):
        """Ensure the background worker that sequences moth creation is running"""
        if self._generation_thread and self._generation_thread.is_alive():
            return
        self._generation_stop.clear()
        self._generation_thread = threading.Thread(
            target=self._run_generation_queue,
            name="MothGenerationQueue",
            daemon=True,
        )
        self._generation_thread.start()

    def _enqueue_generation_task(
        self,
        directory_path: str,
        source: str = "new_directory",
        settle_delay: Optional[float] = None,
    ):
        """Queue a directory for moth generation with enforced spacing"""
        if settle_delay is None:
            settle_delay = self.directory_settle_delay
        delay_seconds = max(0.0, float(settle_delay))
        task = (time.time(), directory_path, source, delay_seconds)
        self._generation_queue.put(task)
        self.logger.debug(
            "Queued directory for generation: %s (source=%s, delay=%.1fs)",
            directory_path,
            source,
            delay_seconds,
        )

    def _run_generation_queue(self):
        """Background worker that enforces ordering and spacing for new moths"""
        while True:
            try:
                task = self._generation_queue.get(timeout=1)
            except queue.Empty:
                if self._generation_stop.is_set():
                    break
                continue

            if task is None:
                self._generation_queue.task_done()
                break

            detected_time, directory_path, source, settle_delay = task

            if not self.is_running:
                self.logger.debug(
                    "Skipping queued directory %s because controller is not running",
                    directory_path,
                )
                self._generation_queue.task_done()
                continue

            extra_delay = max(0.0, settle_delay)
            if extra_delay > 0:
                self.logger.debug(
                    "Applying initial delay of %.1fs for directory %s",
                    extra_delay,
                    directory_path,
                )
                if self._generation_stop.wait(extra_delay):
                    self._generation_queue.task_done()
                    return

            with self._generation_lock:
                if not self.is_running:
                    self._generation_queue.task_done()
                    continue

                if self._last_generation_time > 0:
                    elapsed = time.time() - self._last_generation_time
                    if elapsed < self.min_generation_interval:
                        enforcement_wait = self.min_generation_interval - elapsed
                        self.logger.info(
                            "Enforcing %.1fs spacing before generating moth from %s",
                            enforcement_wait,
                            directory_path,
                        )
                        if self._generation_stop.wait(enforcement_wait):
                            self._generation_queue.task_done()
                            return

                self.logger.info(
                    "Processing scheduled directory: %s (source=%s)",
                    directory_path,
                    source,
                )
                self._process_new_directory_immediate(directory_path, source=source)
                self._last_generation_time = time.time()

            self._generation_queue.task_done()
    
    def _test_ollama_connection(self) -> bool:
        """Test Ollama API connectivity and model availability"""
        try:
            # Test basic API connectivity
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            if response.status_code != 200:
                self.logger.error(f"Ollama API not responding: {response.status_code}")
                return False
            
            # Check if specified model is available
            models = response.json().get("models", [])
            model_names = [model.get("name", "") for model in models]
            
            if self.ollama_model not in model_names:
                self.logger.error(f"Model '{self.ollama_model}' not found in Ollama. Available models: {model_names}")
                return False
            
            # Test a simple generation request
            test_payload = {
                "model": self.ollama_model,
                "prompt": "Test prompt",
                "stream": False
            }
            
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json=test_payload,
                timeout=10
            )
            
            if response.status_code != 200:
                self.logger.error(f"Ollama generation test failed: {response.status_code} - {response.text}")
                return False
            
            result = response.json()
            if not result.get("response"):
                self.logger.error("Ollama returned empty response in test")
                return False
            
            return True
            
        except requests.exceptions.Timeout:
            self.logger.error("Ollama connection timeout")
            return False
        except requests.exceptions.ConnectionError:
            self.logger.error(f"Cannot connect to Ollama at {self.ollama_host}")
            return False
        except Exception as e:
            self.logger.error(f"Ollama connectivity test error: {e}")
            return False
    
    def _clean_prompt_content(self, prompt: str) -> str:
        """Remove <think></think> tags and their content from prompt"""
        # Remove <think></think> blocks (case insensitive, multiline)
        cleaned = re.sub(r'<think>.*?</think>', '', prompt, flags=re.IGNORECASE | re.DOTALL)
        # Clean up extra whitespace
        cleaned = ' '.join(cleaned.split())
        return cleaned.strip()
    
    def _is_wsl_environment(self) -> bool:
        """Check if running in WSL environment"""
        try:
            # Check if /proc/version contains 'microsoft' (WSL signature)
            with open('/proc/version', 'r') as f:
                version_info = f.read().lower()
                return 'microsoft' in version_info or 'wsl' in version_info
        except:
            return False
    
    def _is_windows_path(self, path: str) -> bool:
        r"""Check if path is in Windows format (e.g., C:\path or D:\path)"""
        return bool(re.match(r'^[A-Za-z]:[/\\]', path))
    
    def _windows_to_wsl_path(self, windows_path: str) -> str:
        """Convert Windows path to WSL path"""
        if not self._is_wsl_environment():
            return windows_path
        
        try:
            # Use wslpath command to convert Windows path to WSL path
            result = subprocess.run(['wslpath', windows_path], 
                                  capture_output=True, text=True, check=True)
            wsl_path = result.stdout.strip()
            self.logger.info(f"Converted Windows path to WSL: {windows_path} -> {wsl_path}")
            return wsl_path
        except subprocess.CalledProcessError as e:
            self.logger.warning(f"Failed to convert Windows path {windows_path}: {e}")
            return windows_path
        except FileNotFoundError:
            self.logger.warning("wslpath command not found, using original path")
            return windows_path
    
    def _wsl_to_windows_path(self, wsl_path: str) -> str:
        """Convert WSL path to Windows path for UDP commands"""
        if not self._is_wsl_environment():
            return wsl_path
        
        try:
            # Use wslpath with -w flag to convert WSL path to Windows path
            result = subprocess.run(['wslpath', '-w', wsl_path], 
                                  capture_output=True, text=True, check=True)
            windows_path = result.stdout.strip()
            self.logger.info(f"Converted WSL path to Windows: {wsl_path} -> {windows_path}")
            return windows_path
        except subprocess.CalledProcessError as e:
            self.logger.warning(f"Failed to convert WSL path {wsl_path}: {e}")
            return wsl_path
        except FileNotFoundError:
            self.logger.warning("wslpath command not found, using original path")
            return wsl_path
    
    def _ensure_absolute_path(self, path: str) -> str:
        """Convert relative path to absolute path if needed, with WSL path conversion"""
        # First convert to absolute path if needed
        if not os.path.isabs(path):
            absolute_path = os.path.abspath(path)
            self.logger.info(f"Converted relative path to absolute: {path} -> {absolute_path}")
            path = absolute_path
        
        # If in WSL and path looks like a Windows path, convert it
        if self._is_wsl_environment() and (path.startswith('C:') or path.startswith('D:') or 
                                          path.startswith('E:') or '\\' in path):
            path = self._windows_to_wsl_path(path)
        
        return path
    
    def _is_directory_from_today(self, directory_name: str) -> bool:
        """Check if directory name indicates it's from today based on format: YYYYMMDD_HHMMSS"""
        try:
            # Extract date part from directory name (first 8 characters)
            if len(directory_name) < 8:
                return False
            
            date_part = directory_name[:8]
            
            # Check if it's all digits
            if not date_part.isdigit():
                return False
            
            # Parse the date
            year = int(date_part[:4])
            month = int(date_part[4:6])
            day = int(date_part[6:8])
            
            # Get today's date
            today = time.localtime()
            today_year = today.tm_year
            today_month = today.tm_mon
            today_day = today.tm_mday
            
            # Compare dates
            is_today = (year == today_year and month == today_month and day == today_day)
            
            if not is_today:
                self.logger.debug(f"Directory {directory_name} is not from today ({today_year:04d}{today_month:02d}{today_day:02d}), skipping")
            
            return is_today
            
        except (ValueError, IndexError) as e:
            self.logger.debug(f"Could not parse date from directory name {directory_name}: {e}")
            return False  # If we can't parse the date, assume it's not from today
    
    def _handle_udp_message(self, message: str):
        """Handle incoming UDP messages"""
        self.logger.info(f"Received UDP message: {message}")
        
        if message.startswith("Generated moth:"):
            moth_id = message.split(":")[1].strip()
            self.logger.info(f"Moth generation confirmed: {moth_id}")
        elif message.startswith("Killed moth:"):
            moth_id = message.split(":")[1].strip()
            if moth_id in self.moths:
                self.moths[moth_id].is_alive = False
            self.logger.info(f"Moth kill confirmed: {moth_id}")
    
    def start(self):
        """Start the moth controller"""
        if not self.udp_client.start():
            self.logger.error("Failed to start UDP client")
            return False
        
        self.is_running = True
        self._last_generation_time = 0.0
        self._start_generation_worker()
        
        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_directories, daemon=True)
        self.monitor_thread.start()
        
        # Start lifecycle management thread
        self.lifecycle_thread = threading.Thread(target=self._manage_lifecycle, daemon=True)
        self.lifecycle_thread.start()
        
        # Start auto breeding thread if enabled
        if self.auto_breeding_enabled:
            self.breeding_thread = threading.Thread(target=self._manage_auto_breeding, daemon=True)
            self.breeding_thread.start()
        
        self.logger.info("Moth Controller started")
        return True
    
    def stop(self):
        """Stop the moth controller"""
        if getattr(self, "_stopped", False):
            return

        self._stopped = True
        self.is_running = False
        self._generation_stop.set()
        try:
            self._generation_queue.put_nowait(None)
        except Exception:
            pass
        try:
            if self._generation_thread and self._generation_thread.is_alive():
                self._generation_thread.join(timeout=2.0)
        except Exception:
            pass

        try:
            if getattr(self, "udp_client", None):
                self.udp_client.stop()
        except Exception:
            pass

        self._ollama_monitor_stop.set()
        try:
            if self._ollama_monitor_thread and self._ollama_monitor_thread.is_alive():
                self._ollama_monitor_thread.join(timeout=2.0)
        except Exception:
            pass
        
        # Generate and save session report
        try:
            self._save_session_report()
        except Exception as exc:
            if hasattr(self, "logger"):
                self.logger.error(f"Error during shutdown report generation: {exc}")
        
        if hasattr(self, "logger"):
            self.logger.info("Moth Controller stopped")
    
    def _monitor_directories(self):
        """Monitor directories for new subdirectories"""
        # Get the watch directory path from config
        watch_dir_str = self.config["monitoring"]["watch_directory"]
        
        # Check if it's a Windows path format (e.g., C:\path or D:\path)
        if self._is_windows_path(watch_dir_str):
            # Convert Windows path to WSL path
            watch_dir_str = self._windows_to_wsl_path(watch_dir_str)
        elif not os.path.isabs(watch_dir_str):
            # Convert relative path to absolute path
            watch_dir_str = os.path.abspath(watch_dir_str)
        
        watch_dir = Path(watch_dir_str)
        scan_interval = self.config["monitoring"]["scan_interval"]
        
        self.logger.info(f"Starting directory monitoring: {watch_dir}")
        self.logger.info(f"Debug mode: {'enabled' if self.debug_mode else 'disabled'} - {'processing all directories' if self.debug_mode else 'only processing directories from today'}")
        
        # Check for initial moths on startup
        self._check_and_create_initial_moths(watch_dir)
        
        while self.is_running:
            try:
                if watch_dir.exists():
                    # Get all directories
                    all_dirs = {str(d) for d in watch_dir.iterdir() if d.is_dir()}
                    
                    # Filter directories based on debug mode
                    if self.debug_mode:
                        # In debug mode, process all directories
                        current_dirs = all_dirs
                        self.logger.debug("Debug mode: processing all directories")
                    else:
                        # In production mode, only process directories from today
                        current_dirs = set()
                        for dir_path in all_dirs:
                            dir_name = os.path.basename(dir_path)
                            if self._is_directory_from_today(dir_name):
                                current_dirs.add(dir_path)
                        
                        self.logger.debug(f"Production mode: filtered {len(current_dirs)} directories from today out of {len(all_dirs)} total")
                    
                    new_dirs = current_dirs - self.monitored_directories
                    
                    if new_dirs:
                        self.logger.info(f"Found {len(new_dirs)} new directories to process")
                    
                    for i, new_dir in enumerate(new_dirs):
                        if i > 0:  # Add 1 second cooldown between generations (except for first one)
                            time.sleep(1)
                        # Add to monitored immediately to prevent duplicate processing
                        self.monitored_directories.add(new_dir)
                        # Queue directory so generation worker enforces spacing
                        self._enqueue_generation_task(new_dir)
                
                time.sleep(scan_interval)
                
            except Exception as e:
                self.logger.error(f"Error monitoring directories: {e}")
                time.sleep(scan_interval)
    
    def _process_new_directory_immediate(self, directory_path: str, source: str = "new_directory"):
        """Process a directory immediately without delay"""
        self.logger.info(f"Processing directory: {directory_path}")
        
        # Construct texture path
        texture_pattern = self.config["monitoring"]["texture_path_pattern"]
        texture_path = os.path.join(directory_path, texture_pattern)
        
        # Construct prompt path
        prompt_path = os.path.join(directory_path, "prompt.txt")
        
        attempt_count = 0
        while True:
            if not self.is_running or self._generation_stop.is_set():
                self.logger.debug(
                    "Generation aborted while waiting for texture: %s",
                    texture_path,
                )
                return

            if os.path.exists(texture_path) and os.access(texture_path, os.R_OK):
                if attempt_count:
                    self.logger.info(
                        "Texture %s became available after %d seconds",
                        texture_path,
                        attempt_count,
                    )
                break

            if attempt_count == 0:
                self.logger.info(
                    "Texture not ready for %s; polling every 1s until available",
                    directory_path,
                )
            elif attempt_count % 30 == 0:
                self.logger.info(
                    "Still waiting for texture %s after %d seconds",
                    texture_path,
                    attempt_count,
                )

            attempt_count += 1

            if self._generation_stop.wait(1.0):
                return

        # Read prompt text (may be empty if file missing)
        prompt_text = self._read_prompt_file(prompt_path)
        self._create_moth_from_texture(directory_path, texture_path, prompt_text, source)
    
    def _check_and_create_initial_moths(self, watch_dir: Path):
        """Check for initial moths on startup, fallback to yesterday's directories if no today's directories found"""
        try:
            if not watch_dir.exists():
                self.logger.warning(f"Watch directory does not exist: {watch_dir}")
                return
            
            # Get all directories
            all_dirs = [d for d in watch_dir.iterdir() if d.is_dir()]
            
            # Check for today's directories
            today_dirs = []
            for dir_path in all_dirs:
                dir_name = dir_path.name
                if self._is_directory_from_today(dir_name):
                    today_dirs.append(dir_path)
            
            if today_dirs:
                self.logger.info(f"Found {len(today_dirs)} directories from today, processing them as initial moths")
                for dir_path in today_dirs[:3]:  # Limit to first 3 for initial moths
                    self._create_initial_moth_from_directory(str(dir_path), "today_initial")
                    self.monitored_directories.add(str(dir_path))
            else:
                self.logger.info("No directories from today found, looking for yesterday's directories")
                yesterday_dirs = self._get_yesterday_directories(all_dirs)
                
                if yesterday_dirs:
                    self.logger.info(f"Found {len(yesterday_dirs)} directories from yesterday, using 3 as initial moths")
                    for dir_path in yesterday_dirs[:3]:  # Take first 3 from yesterday
                        self.logger.info(f"Scheduling initial moth from yesterday's directory: {dir_path}")
                        self._create_initial_moth_from_directory(str(dir_path), "yesterday_initial")
                        self.monitored_directories.add(str(dir_path))
                else:
                    self.logger.warning("No suitable directories found for initial moths")
                    
        except Exception as e:
            self.logger.error(f"Error checking for initial moths: {e}")
    
    def _get_yesterday_directories(self, all_dirs: list) -> list:
        """Get directories from yesterday, sorted by modification time"""
        try:
            # Get yesterday's date
            yesterday = time.localtime(time.time() - 24 * 3600)  # 24 hours ago
            yesterday_str = f"{yesterday.tm_year:04d}{yesterday.tm_mon:02d}{yesterday.tm_mday:02d}"
            
            yesterday_dirs = []
            for dir_path in all_dirs:
                dir_name = dir_path.name
                if len(dir_name) >= 8 and dir_name[:8] == yesterday_str:
                    # Verify it has required files
                    texture_pattern = self.config["monitoring"]["texture_path_pattern"]
                    texture_path = os.path.join(str(dir_path), texture_pattern)
                    if os.path.exists(texture_path):
                        yesterday_dirs.append(dir_path)
            
            # Sort by modification time (newest first)
            yesterday_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            
            self.logger.info(f"Found {len(yesterday_dirs)} valid directories from yesterday ({yesterday_str})")
            return yesterday_dirs
            
        except Exception as e:
            self.logger.error(f"Error getting yesterday's directories: {e}")
            return []
    
    def _create_initial_moth_from_directory(self, directory_path: str, source: str):
        """Schedule initial moth creation from an existing directory"""
        self.logger.info(f"Scheduling initial moth from directory: {directory_path}")
        
        # Construct texture path
        texture_pattern = self.config["monitoring"]["texture_path_pattern"]
        texture_path = os.path.join(directory_path, texture_pattern)
        
        # Only queue if texture is present; otherwise warn and skip
        if os.path.exists(texture_path):
            self._enqueue_generation_task(directory_path, source=source, settle_delay=0.0)
        else:
            self.logger.warning(f"Texture file not found for initial moth: {texture_path}")
    
    def _read_prompt_file(self, prompt_path: str) -> str:
        """Read prompt text from prompt.txt file"""
        try:
            if os.path.exists(prompt_path):
                # Try different encodings to handle various file formats
                encodings = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'latin-1']
                prompt_text = ""
                
                for encoding in encodings:
                    try:
                        with open(prompt_path, 'r', encoding=encoding) as f:
                            prompt_text = f.read().strip()
                        self.logger.debug(f"Successfully read prompt file with {encoding} encoding")
                        break
                    except UnicodeDecodeError:
                        continue
                
                if not prompt_text:
                    self.logger.warning(f"Could not decode prompt file with any supported encoding: {prompt_path}")
                    return ""
                
                # Clean prompt content before returning
                cleaned_prompt = self._clean_prompt_content(prompt_text)
                self.logger.info(f"Read prompt from {prompt_path}: {cleaned_prompt[:50]}...")
                return cleaned_prompt
            else:
                self.logger.warning(f"Prompt file not found: {prompt_path}")
                return ""
        except Exception as e:
            self.logger.error(f"Error reading prompt file {prompt_path}: {e}")
            return ""
    
    def _merge_prompts_with_ollama(self, prompt1: str, prompt2: str) -> str:
        """Use Ollama to merge two prompts into one coherent prompt"""
        if not self.ollama_enabled:
            # Fallback to simple concatenation if Ollama is disabled
            fallback_prompt = f"Offspring of: [{prompt1}] + [{prompt2}]"
            return self._clean_prompt_content(fallback_prompt)
        
        try:
            # Format the prompt using the template
            safe_prompt1 = prompt1.replace("{", "{{").replace("}", "}}")
            safe_prompt2 = prompt2.replace("{", "{{").replace("}", "}}")

            merged_prompt_request = self.ollama_prompt_template.format(
                prompt1=safe_prompt1,
                prompt2=safe_prompt2
            )
            
            # Prepare Ollama API request
            payload = {
                "model": self.ollama_model,
                "prompt": merged_prompt_request,
                "stream": False
            }
            
            # Send request to Ollama
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json=payload,
                timeout=self.ollama_timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                merged_prompt = result.get("response", "").strip()
                
                if merged_prompt:
                    # Remove <think></think> content from the merged prompt
                    cleaned_prompt = self._clean_prompt_content(merged_prompt)
                    self.logger.info(f"Ollama merged prompts: '{prompt1}' + '{prompt2}' -> '{cleaned_prompt}'")
                    return cleaned_prompt
                else:
                    self.logger.warning("Ollama returned empty response")
                    
            else:
                self.logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                
        except requests.exceptions.Timeout:
            self.logger.error(f"Ollama request timed out after {self.ollama_timeout}s")
            self._disable_ollama("request timeout")
        except requests.exceptions.ConnectionError:
            self.logger.error(f"Could not connect to Ollama at {self.ollama_host}")
            self._disable_ollama("connection error")
        except Exception as e:
            self.logger.error(f"Error calling Ollama API: {e}")
        
        # Fallback to simple concatenation if Ollama fails
        fallback_prompt = f"Offspring of: [{prompt1}] + [{prompt2}]"
        # Clean the fallback prompt as well
        cleaned_fallback = self._clean_prompt_content(fallback_prompt)
        self.logger.info(f"Using fallback prompt: {cleaned_fallback}")
        return cleaned_fallback
    
    def _create_moth_from_texture(self, directory: str, texture_path: str, prompt: str = "", source: str = "new_directory"):
        """Create a new moth from texture file"""
        if len(self.moths) >= self.max_moths:
            self.logger.warning("Maximum moth limit reached, skipping creation")
            return
        
        # Generate unique moth ID
        moth_id = str(uuid.uuid4())
        
        # Create moth info
        moth_info = MothInfo(
            moth_id=moth_id,
            texture_path=texture_path,
            birth_time=time.time(),
            directory=directory,
            prompt=prompt,
            current_lifespan=self.base_lifespan
        )
        
        # Ensure texture path is absolute
        abs_texture_path = self._ensure_absolute_path(texture_path)
        
        # Convert path to Windows format for UDP command if in WSL
        udp_texture_path = self._wsl_to_windows_path(abs_texture_path)
        
        # Send generation command with prompt
        print(f"Creating new moth: {moth_id} with texture: {abs_texture_path}")
        success = self.udp_client.generate_new_moth(moth_id, udp_texture_path, prompt)
        
        if success:
            self.moths[moth_id] = moth_info
            self._record_event("birth", moth_id, {
                "texture_path": texture_path,
                "prompt": prompt,
                "directory": directory,
                "source": source
            })
            self.logger.info(f"Created new moth: {moth_id} with texture: {texture_path}")
        else:
            self.logger.error(f"Failed to create moth: {moth_id}")
    
    def _manage_lifecycle(self):
        """Manage moth lifecycle with dynamic lifespan adjustment"""
        while self.is_running:
            try:
                current_time = time.time()
                alive_moths = [moth for moth in self.moths.values() if moth.is_alive]
                alive_count = len(alive_moths)
                
                self.logger.debug(f"Lifecycle check: {alive_count} alive moths (min: {self.min_moths}, max: {self.max_moths})")
                
                # Adjust lifespans based on population needs
                self._adjust_lifespans_based_on_population(alive_moths, alive_count)
                
                # Check for moths that should die based on their individual lifespans
                moths_to_kill = []
                for moth_id, moth_info in self.moths.items():
                    if moth_info.is_alive and not moth_info.is_breeding:  # Skip breeding moths
                        age = current_time - moth_info.birth_time
                        if age > moth_info.current_lifespan:
                            moths_to_kill.append(moth_id)
                
                # Kill old moths, but respect minimum population
                for moth_id in moths_to_kill:
                    # Only kill if we won't go below minimum after this death
                    if alive_count > self.min_moths:
                        self._kill_moth(moth_id, "age")
                        alive_count -= 1
                    else:
                        # Extend lifespan instead of killing to maintain minimum population
                        self._extend_moth_lifespan(moth_id, "population_maintenance")
                
                time.sleep(self.lifecycle_check_interval)
                
            except Exception as e:
                self.logger.error(f"Error managing lifecycle: {e}")
                time.sleep(self.lifecycle_check_interval)
    
    def _manage_auto_breeding(self):
        """Manage automatic breeding between suitable moths"""
        while self.is_running:
            try:
                current_time = time.time()
                
                # Get eligible moths for breeding
                eligible_moths = self._get_eligible_moths_for_breeding(current_time)
                
                if len(eligible_moths) >= 2:
                    # Randomly select two moths for breeding
                    moth1, moth2 = random.sample(eligible_moths, 2)
                    
                    self.logger.info(f"Auto breeding attempt: {moth1.moth_id[:8]} + {moth2.moth_id[:8]}")
                    success = self.mate_moths(moth1.moth_id, moth2.moth_id)
                    
                    if success:
                        self.logger.info(f"Auto breeding successful: {moth1.moth_id[:8]} + {moth2.moth_id[:8]}")
                    else:
                        self.logger.warning(f"Auto breeding failed: {moth1.moth_id[:8]} + {moth2.moth_id[:8]}")
                
                # Wait for next breeding check with some randomness
                sleep_time = random.uniform(
                    self.breeding_check_interval * 0.8,
                    self.breeding_check_interval * 1.2
                )
                time.sleep(sleep_time)
                
            except Exception as e:
                self.logger.error(f"Error managing auto breeding: {e}")
                time.sleep(self.breeding_check_interval)
    
    def _get_eligible_moths_for_breeding(self, current_time: float) -> list:
        """Get list of moths eligible for breeding"""
        eligible_moths = []
        
        for moth in self.moths.values():
            if moth.current_lifespan is None:
                continue

            if not moth.is_alive:
                continue
                
            # Skip if moth is currently breeding
            if moth.is_breeding:
                continue

            # Ensure enough remaining lifespan before allowing breeding
            age = current_time - moth.birth_time
            remaining_lifespan = moth.current_lifespan - age
            if remaining_lifespan < self.min_remaining_lifespan_for_breeding:
                self.logger.debug(
                    "跳过蛾子 %s：剩余寿命 %.1fs 低于阈值 %.1fs",
                    moth.moth_id[:8],
                    remaining_lifespan,
                    self.min_remaining_lifespan_for_breeding,
                )
                continue
            
            # Skip third generation moths (generation >= 3)
            if moth.generation >= 3:
                continue
            
            # Check breeding cooldown
            if moth.last_mating_time is not None:
                time_since_last_mating = current_time - moth.last_mating_time
                breeding_interval = random.uniform(
                    self.min_breeding_interval,
                    self.max_breeding_interval
                )
                
                if time_since_last_mating < breeding_interval:
                    continue
            
            eligible_moths.append(moth)
        
        return eligible_moths
    
    def _kill_moth(self, moth_id: str, reason: str = "manual"):
        """Kill a moth"""
        if moth_id not in self.moths:
            self.logger.warning(f"Moth not found: {moth_id}")
            return False
        
        success = self.udp_client.kill_moth(moth_id)
        
        if success:
            current_time = time.time()
            moth = self.moths[moth_id]
            moth.is_alive = False
            moth.is_dead = True
            moth.death_time = current_time
            moth.death_reason = reason
            
            age = current_time - moth.birth_time
            self._record_event("death", moth_id, {
                "reason": reason,
                "age_seconds": age,
                "breeding_count": moth.breeding_count
            })
            self.logger.info(f"Killed moth {moth_id} (reason: {reason})")
        else:
            self.logger.error(f"Failed to kill moth: {moth_id}")
        
        return success
    
    def _adjust_lifespans_based_on_population(self, alive_moths: list, alive_count: int):
        """Adjust moth lifespans based on current population needs"""
        if alive_count < self.min_moths:
            # Population too low - extend lifespans to keep moths alive longer
            self._extend_lifespans_for_all(alive_moths, "low_population")
        elif alive_count > self.max_moths:
            # Population too high - reduce lifespans to allow natural deaths
            self._reduce_lifespans_for_oldest(alive_moths, alive_count - self.max_moths)
    
    def _extend_lifespans_for_all(self, alive_moths: list, reason: str):
        """Extend lifespans for all living moths when population is low"""
        for moth in alive_moths:
            current_age = time.time() - moth.birth_time
            # Only extend if moth is getting close to death
            if current_age > (moth.current_lifespan * 0.8):
                self._extend_moth_lifespan(moth.moth_id, reason)
    
    def _reduce_lifespans_for_oldest(self, alive_moths: list, reduce_count: int):
        """Reduce lifespans for oldest moths when population is high"""
        # Sort by age (oldest first)
        oldest_moths = sorted(alive_moths, key=lambda m: m.birth_time)[:reduce_count]
        
        for moth in oldest_moths:
            new_lifespan = max(
                moth.current_lifespan / self.lifespan_adjustment_factor,
                self.min_lifespan
            )
            
            if new_lifespan != moth.current_lifespan:
                moth.current_lifespan = new_lifespan
                self.logger.info(f"Reduced lifespan for moth {moth.moth_id[:8]} to {new_lifespan:.1f}s (overpopulation)")
    
    def _extend_moth_lifespan(self, moth_id: str, reason: str):
        """Extend a specific moth's lifespan"""
        if moth_id not in self.moths:
            return
        
        moth = self.moths[moth_id]
        old_lifespan = moth.current_lifespan
        new_lifespan = min(
            moth.current_lifespan * self.lifespan_adjustment_factor,
            self.max_lifespan
        )
        
        if new_lifespan != old_lifespan:
            moth.current_lifespan = new_lifespan
            moth.lifespan_extensions += 1
            self._record_event("lifespan_extension", moth_id, {
                "reason": reason,
                "old_lifespan": old_lifespan,
                "new_lifespan": new_lifespan,
                "extension_count": moth.lifespan_extensions
            })
            self.logger.info(f"Extended lifespan for moth {moth_id[:8]} from {old_lifespan:.1f}s to {new_lifespan:.1f}s ({reason})")
    
    def mate_moths(self, moth_id1: str, moth_id2: str) -> bool:
        """Mate two moths"""
        if moth_id1 not in self.moths or moth_id2 not in self.moths:
            self.logger.warning(f"One or both moths not found: {moth_id1}, {moth_id2}")
            return False
        
        moth1 = self.moths[moth_id1]
        moth2 = self.moths[moth_id2]
        
        if not moth1.is_alive or not moth2.is_alive:
            self.logger.warning(f"One or both moths are dead: {moth_id1}, {moth_id2}")
            return False
        
        if not self.allow_multiple_breeding and (moth1.has_mated or moth2.has_mated):
            self.logger.warning(f"One or both moths have already mated: {moth_id1}, {moth_id2}")
            return False
        
        # Check if either moth is third generation or higher
        if moth1.generation >= 3 or moth2.generation >= 3:
            self.logger.warning(f"Third generation moths cannot breed: {moth_id1} (gen {moth1.generation}), {moth_id2} (gen {moth2.generation})")
            return False
        
        success = self.udp_client.mating_moth(moth_id1, moth_id2)
        
        if success:
            current_time = time.time()
            
            # Set breeding state - this pauses their life countdown
            moth1.is_breeding = True
            moth1.breeding_start_time = current_time
            moth2.is_breeding = True
            moth2.breeding_start_time = current_time
            
            moth1.has_mated = True
            moth1.last_mating_time = current_time
            moth1.breeding_count += 1
            if moth1.mate_history is None:
                moth1.mate_history = []
            moth1.mate_history.append(moth_id2)
            
            moth2.has_mated = True
            moth2.last_mating_time = current_time
            moth2.breeding_count += 1
            if moth2.mate_history is None:
                moth2.mate_history = []
            moth2.mate_history.append(moth_id1)
            
            self._record_event("mating", moth_id1, {
                "partner_id": moth_id2,
                "moth1_breeding_count": moth1.breeding_count,
                "moth2_breeding_count": moth2.breeding_count
            })
            self._record_event("mating", moth_id2, {
                "partner_id": moth_id1,
                "moth1_breeding_count": moth1.breeding_count,
                "moth2_breeding_count": moth2.breeding_count
            })
            
            self.logger.info(f"Moths mated successfully: {moth_id1} + {moth_id2}")
            
            # Generate offspring texture using genetic algorithm
            offspring_texture = self._generate_offspring_texture(moth1.texture_path, moth2.texture_path)
            
            if offspring_texture:
                # Create offspring moth
                offspring_id = self._create_offspring_moth(moth_id1, moth_id2, offspring_texture)
                if offspring_id:
                    self.logger.info(f"Breeding complete! New offspring: {offspring_id}")
                else:
                    self.logger.error("Failed to create offspring moth")
            else:
                self.logger.error("Failed to generate offspring texture")
            
            # End breeding state - resume life countdown
            self._end_breeding_state(moth_id1, moth_id2)
        else:
            self.logger.error(f"Failed to mate moths: {moth_id1}, {moth_id2}")
        
        return success
    
    def _end_breeding_state(self, moth_id1: str, moth_id2: str):
        """End breeding state and adjust lifespans to account for breeding time"""
        if moth_id1 in self.moths and moth_id2 in self.moths:
            current_time = time.time()
            moth1 = self.moths[moth_id1]
            moth2 = self.moths[moth_id2]
            
            # Calculate breeding duration and extend lifespan accordingly
            breeding_life_bonus = 30  # 30 seconds breeding bonus
            
            if moth1.is_breeding and moth1.breeding_start_time:
                breeding_duration = current_time - moth1.breeding_start_time
                total_extension = breeding_duration + breeding_life_bonus
                old_lifespan = moth1.current_lifespan
                moth1.current_lifespan += total_extension
                moth1.is_breeding = False
                moth1.breeding_start_time = None
                
                # Record breeding bonus event
                self._record_event("breeding_bonus", moth_id1, {
                    "breeding_duration": breeding_duration,
                    "bonus_seconds": breeding_life_bonus,
                    "total_extension": total_extension,
                    "old_lifespan": old_lifespan,
                    "new_lifespan": moth1.current_lifespan
                })
                
                self.logger.info(f"Moth {moth_id1[:8]} finished breeding, lifespan extended by {breeding_duration:.1f}s + {breeding_life_bonus}s bonus = {total_extension:.1f}s total")
            
            if moth2.is_breeding and moth2.breeding_start_time:
                breeding_duration = current_time - moth2.breeding_start_time
                total_extension = breeding_duration + breeding_life_bonus
                old_lifespan = moth2.current_lifespan
                moth2.current_lifespan += total_extension
                moth2.is_breeding = False
                moth2.breeding_start_time = None
                
                # Record breeding bonus event
                self._record_event("breeding_bonus", moth_id2, {
                    "breeding_duration": breeding_duration,
                    "bonus_seconds": breeding_life_bonus,
                    "total_extension": total_extension,
                    "old_lifespan": old_lifespan,
                    "new_lifespan": moth2.current_lifespan
                })
                
                self.logger.info(f"Moth {moth_id2[:8]} finished breeding, lifespan extended by {breeding_duration:.1f}s + {breeding_life_bonus}s bonus = {total_extension:.1f}s total")
    
    def _generate_offspring_texture(self, parent1_texture: str, parent2_texture: str) -> str:
        """Generate new texture by blending two parent textures using genetic algorithm"""
        try:
            # Create unique offspring texture name
            offspring_id = str(uuid.uuid4())[:8]
            offspring_filename = f"offspring_{offspring_id}.png"
            offspring_path = os.path.join(self.breeding_output_dir, offspring_filename)
            
            # Initialize genetic mask blender
            blender = GeneticMaskBlender(
                parent1_texture, 
                parent2_texture,
                mask_resolution=tuple(self.config["moth_settings"]["mask_resolution"]),
                population_size=self.config["moth_settings"]["population_size"],
                generations=self.config["moth_settings"]["generations"],
                mutation_rate=self.config["moth_settings"]["mutation_rate"]
            )
            
            # Run genetic algorithm to find optimal blend
            self.logger.info(f"Starting texture blending: {parent1_texture} + {parent2_texture}")
            best_mask, best_blend = blender.run()
            
            # Resize and save the offspring texture
            offspring_texture = cv2.resize(best_blend, (512, 512))
            cv2.imwrite(offspring_path, offspring_texture)
            
            self.logger.info(f"Generated offspring texture: {offspring_path}")
            return offspring_path
            
        except Exception as e:
            self.logger.error(f"Error generating offspring texture: {e}")
            return None
    
    def _create_offspring_moth(self, parent1_id: str, parent2_id: str, offspring_texture: str):
        """Create a new moth from offspring texture"""
        if len(self.moths) >= self.max_moths:
            self.logger.warning("Maximum moth limit reached, cannot create offspring")
            return None
        
        # Generate unique offspring moth ID
        offspring_moth_id = str(uuid.uuid4())
        
        # Generate offspring prompt from parents using Ollama
        parent1 = self.moths[parent1_id]
        parent2 = self.moths[parent2_id]
        offspring_prompt = self._merge_prompts_with_ollama(parent1.prompt, parent2.prompt)
        
        # Calculate offspring generation (max of parents + 1)
        offspring_generation = max(parent1.generation, parent2.generation) + 1
        
        # Create moth info for offspring
        offspring_info = MothInfo(
            moth_id=offspring_moth_id,
            texture_path=offspring_texture,
            birth_time=time.time(),
            directory=f"offspring_from_{parent1_id[:8]}_{parent2_id[:8]}",
            prompt=offspring_prompt,
            current_lifespan=self.base_lifespan,
            generation=offspring_generation
        )
        
        # Save offspring prompt file alongside texture
        self._save_offspring_prompt_file(offspring_texture, offspring_prompt, parent1.prompt, parent2.prompt)
        
        # Ensure offspring texture path is absolute
        abs_offspring_texture = self._ensure_absolute_path(offspring_texture)
        
        # Convert path to Windows format for UDP command if in WSL
        udp_offspring_texture = self._wsl_to_windows_path(abs_offspring_texture)
        
        # Send birth command (for offspring moths) with prompt
        success = self.udp_client.birth_moth(offspring_moth_id, udp_offspring_texture, offspring_prompt)
        
        if success:
            self.moths[offspring_moth_id] = offspring_info
            self._record_event("birth", offspring_moth_id, {
                "parent1_id": parent1_id,
                "parent2_id": parent2_id,
                "texture_path": offspring_texture,
                "prompt": offspring_prompt,
                "source": "breeding",
                "generation": offspring_generation,
                "parent1_generation": parent1.generation,
                "parent2_generation": parent2.generation
            })
            self.logger.info(f"Created offspring moth: {offspring_moth_id} from parents {parent1_id} + {parent2_id}")
            return offspring_moth_id
        else:
            self.logger.error(f"Failed to create offspring moth: {offspring_moth_id}")
            return None
    
    def _save_offspring_prompt_file(self, texture_path: str, offspring_prompt: str, parent1_prompt: str, parent2_prompt: str):
        """Save offspring prompt and parent prompts to a text file alongside the texture"""
        try:
            # Get the directory and filename from texture path
            texture_path_obj = Path(texture_path)
            texture_dir = texture_path_obj.parent
            texture_name = texture_path_obj.stem  # filename without extension
            
            # Create prompt filename (same as texture but with .txt extension)
            prompt_filename = f"{texture_name}.txt"
            prompt_path = texture_dir / prompt_filename
            
            # Prepare content with offspring prompt and parent prompts
            content = f"""Offspring Prompt:
{offspring_prompt}

Parent 1 Prompt:
{parent1_prompt}

Parent 2 Prompt:
{parent2_prompt}

Generated at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}
"""
            
            # Write to file with UTF-8 encoding
            with open(prompt_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            self.logger.info(f"Saved offspring prompt file: {prompt_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving offspring prompt file: {e}")
    
    def _generate_session_report(self) -> str:
        """Generate a detailed session report in Markdown format"""
        try:
            session_end_time = time.time()
            session_duration = session_end_time - self.session_start_time
            
            # Calculate statistics
            total_moths = len(self.moths)
            alive_moths = sum(1 for moth in self.moths.values() if moth.is_alive)
            dead_moths = sum(1 for moth in self.moths.values() if moth.is_dead)
            
            # Count births and deaths from events
            birth_events = [e for e in self.events if e.event_type == "birth"]
            death_events = [e for e in self.events if e.event_type == "death"]
            mating_events = [e for e in self.events if e.event_type == "mating"]
            lifespan_extension_events = [e for e in self.events if e.event_type == "lifespan_extension"]
            breeding_bonus_events = [e for e in self.events if e.event_type == "breeding_bonus"]
            
            # Count different types of births
            breeding_births = sum(1 for e in birth_events if e.details.get("source") == "breeding")
            new_directory_births = sum(1 for e in birth_events if e.details.get("source") == "new_directory")
            today_initial_births = sum(1 for e in birth_events if e.details.get("source") == "today_initial")
            yesterday_initial_births = sum(1 for e in birth_events if e.details.get("source") == "yesterday_initial")
            
            # Calculate unique mating pairs (each mating creates 2 events)
            unique_matings = len(mating_events) // 2
            
            # Generate Markdown report content
            report_lines = []
            report_lines.append("# 🦋 Moth Controller Session Report")
            report_lines.append("")
            report_lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
            report_lines.append("")
            
            # Session summary
            report_lines.append("## 📊 会话摘要")
            report_lines.append("")
            report_lines.append(f"- **开始时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.session_start_time))}")
            report_lines.append(f"- **结束时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(session_end_time))}")
            report_lines.append(f"- **运行时长**: {session_duration:.1f} 秒 ({session_duration/60:.1f} 分钟)")
            report_lines.append("")
            
            # Population statistics
            report_lines.append("## 🐛 蛾子统计")
            report_lines.append("")
            report_lines.append("| 统计项目 | 数量 |")
            report_lines.append("|---------|------|")
            report_lines.append(f"| 总蛾子数量 | {total_moths} |")
            report_lines.append(f"| 存活蛾子 | {alive_moths} |")
            report_lines.append(f"| 死亡蛾子 | {dead_moths} |")
            report_lines.append(f"| 从新目录诞生 | {new_directory_births} |")
            report_lines.append(f"| 今日初始蛾子 | {today_initial_births} |")
            report_lines.append(f"| 昨日初始蛾子 | {yesterday_initial_births} |")
            report_lines.append(f"| 通过繁殖诞生 | {breeding_births} |")
            report_lines.append(f"| 总交配次数 | {unique_matings} |")
            report_lines.append(f"| 寿命延长次数 | {len(lifespan_extension_events)} |")
            report_lines.append(f"| 繁殖奖励次数 | {len(breeding_bonus_events)} |")
            report_lines.append("")
            
            # Death reasons
            if death_events:
                death_reasons = {}
                for event in death_events:
                    reason = event.details.get("reason", "unknown")
                    death_reasons[reason] = death_reasons.get(reason, 0) + 1
                
                report_lines.append("## 💀 死亡原因统计")
                report_lines.append("")
                report_lines.append("| 死亡原因 | 数量 |")
                report_lines.append("|---------|------|")
                for reason, count in death_reasons.items():
                    report_lines.append(f"| {reason} | {count} |")
                report_lines.append("")
            
            # Timeline of events
            report_lines.append("## 📅 事件时间线")
            report_lines.append("")
            
            # Sort events by timestamp
            sorted_events = sorted(self.events, key=lambda x: x.timestamp)
            
            seen_mating_pairs = set()

            for event in sorted_events:
                event_time = time.strftime('%H:%M:%S', time.localtime(event.timestamp))
                
                # Get moth prompt instead of ID
                moth_prompt = "未知"
                if event.moth_id and event.moth_id in self.moths:
                    moth_prompt = self.moths[event.moth_id].prompt or "无提示词"
                elif event.details.get("prompt"):
                    moth_prompt = event.details.get("prompt")
                
                if event.event_type == "birth":
                    source = event.details.get("source", "unknown")
                    if source == "breeding":
                        # Get parent prompts
                        parent1_id = event.details.get("parent1_id", "unknown")
                        parent2_id = event.details.get("parent2_id", "unknown")
                        
                        parent1_prompt = "未知"
                        parent2_prompt = "未知"
                        
                        if parent1_id in self.moths:
                            parent1_prompt = self.moths[parent1_id].prompt or "无提示词"
                        if parent2_id in self.moths:
                            parent2_prompt = self.moths[parent2_id].prompt or "无提示词"
                        
                        report_lines.append(f"- **{event_time}** - 🐛 **蛾子诞生**: `{moth_prompt}` (父母: `{parent1_prompt}` + `{parent2_prompt}`)")
                    else:
                        source_labels = {
                            "new_directory": "新目录",
                            "today_initial": "今日初始目录",
                            "yesterday_initial": "昨日初始目录",
                        }
                        label = source_labels.get(source, f"来源: {source}")
                        report_lines.append(f"- **{event_time}** - 🐛 **蛾子诞生**: `{moth_prompt}` ({label})")
                
                elif event.event_type == "death":
                    reason = event.details.get("reason", "unknown")
                    age = event.details.get("age_seconds", 0)
                    breeding_count = event.details.get("breeding_count", 0)
                    report_lines.append(f"- **{event_time}** - 💀 **蛾子死亡**: `{moth_prompt}` (原因: {reason}, 年龄: {age:.1f}s, 繁殖: {breeding_count}次)")
                
                elif event.event_type == "mating":
                    partner_id = event.details.get("partner_id", "unknown")
                    breeding_count = event.details.get("moth1_breeding_count", 0)
                    
                    # Skip duplicate entry for the same mating pair in the same轮次
                    pair_key = tuple(sorted([event.moth_id, partner_id]))
                    unique_key = (pair_key, breeding_count)
                    if unique_key in seen_mating_pairs:
                        continue
                    seen_mating_pairs.add(unique_key)
                    
                    # Get partner prompt
                    partner_prompt = "未知"
                    if partner_id in self.moths:
                        partner_prompt = self.moths[partner_id].prompt or "无提示词"
                    
                    report_lines.append(f"- **{event_time}** - 💕 **蛾子交配**: `{moth_prompt}` + `{partner_prompt}` (第{breeding_count}次繁殖)")
                
                elif event.event_type == "lifespan_extension":
                    reason = event.details.get("reason", "unknown")
                    old_lifespan = event.details.get("old_lifespan", 0)
                    new_lifespan = event.details.get("new_lifespan", 0)
                    report_lines.append(f"- **{event_time}** - ⏰ **寿命延长**: `{moth_prompt}` ({old_lifespan:.1f}s → {new_lifespan:.1f}s, 原因: {reason})")
                
                elif event.event_type == "breeding_bonus":
                    breeding_duration = event.details.get("breeding_duration", 0)
                    bonus_seconds = event.details.get("bonus_seconds", 0)
                    total_extension = event.details.get("total_extension", 0)
                    report_lines.append(f"- **{event_time}** - 🎁 **繁殖奖励**: `{moth_prompt}` (繁殖{breeding_duration:.1f}s + 奖励{bonus_seconds}s = 总计{total_extension:.1f}s)")
            
            report_lines.append("")
            report_lines.append("---")
            report_lines.append("")
            report_lines.append("*由 Moth Controller 自动生成*")
            
            return "\n".join(report_lines)
            
        except Exception as e:
            self.logger.error(f"Error generating session report: {e}")
            return f"# Error\n\nError generating report: {e}"
    
    def _save_session_report(self):
        """Save session report to file"""
        try:
            report_content = self._generate_session_report()
            
            # Create report filename with timestamp
            timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
            report_filename = f"moth_session_report_{timestamp}.md"
            report_path = os.path.join(os.getcwd(), report_filename)
            
            # Save report
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            self.logger.info(f"Session report saved to: {report_path}")
            print(f"\n📊 Session report saved to: {report_filename}")
            
            # Also print summary to console
            print("\n" + "="*50)
            print("SESSION SUMMARY")
            print("="*50)
            
            total_moths = len(self.moths)
            alive_moths = sum(1 for moth in self.moths.values() if moth.is_alive)
            dead_moths = sum(1 for moth in self.moths.values() if moth.is_dead)
            birth_events = [e for e in self.events if e.event_type == "birth"]
            mating_events = [e for e in self.events if e.event_type == "mating"]
            breeding_births = sum(1 for e in birth_events if e.details.get("source") == "breeding")
            new_directory_births = sum(1 for e in birth_events if e.details.get("source") == "new_directory")
            unique_matings = len(mating_events) // 2
            
            print(f"总蛾子数量: {total_moths}")
            print(f"存活: {alive_moths}, 死亡: {dead_moths}")
            print(f"新诞生: {new_directory_births}, 繁殖诞生: {breeding_births}")
            print(f"总交配次数: {unique_matings}")
            print("="*50)
            
        except Exception as e:
            self.logger.error(f"Error saving session report: {e}")
    
    def get_moth_status(self) -> Dict:
        """Get current moth status"""
        alive_moths = sum(1 for moth in self.moths.values() if moth.is_alive)
        dead_moths = sum(1 for moth in self.moths.values() if moth.is_dead)
        mated_moths = sum(1 for moth in self.moths.values() if moth.has_mated)
        
        return {
            "total_moths": len(self.moths),
            "alive_moths": alive_moths,
            "dead_moths": dead_moths,
            "mated_moths": mated_moths,
            "monitored_directories": len(self.monitored_directories),
            "min_moths": self.min_moths,
            "max_moths": self.max_moths,
            "population_status": "normal" if self.min_moths <= alive_moths <= self.max_moths else 
                              ("low" if alive_moths < self.min_moths else "high")
        }
    
    def force_kill_moth(self, moth_id: str) -> bool:
        """Manually kill a specific moth"""
        return self._kill_moth(moth_id, "manual")
    
    def list_moths(self) -> Dict[str, Dict]:
        """List all moths with their info"""
        result = {}
        current_time = time.time()
        for moth_id, moth_info in self.moths.items():
            age = current_time - moth_info.birth_time
            remaining_lifespan = max(0, moth_info.current_lifespan - age) if moth_info.current_lifespan else 0
            
            result[moth_id] = {
                "uuid": moth_info.moth_id,
                "texture_path": moth_info.texture_path,
                "directory": moth_info.directory,
                "prompt": moth_info.prompt,
                "age_seconds": round(age, 2),
                "is_alive": moth_info.is_alive,
                "is_dead": moth_info.is_dead,
                "has_mated": moth_info.has_mated,
                "mate_history": moth_info.mate_history or [],
                "last_mating_time": moth_info.last_mating_time,
                "breeding_count": moth_info.breeding_count,
                "current_lifespan": moth_info.current_lifespan,
                "remaining_lifespan": round(remaining_lifespan, 2),
                "lifespan_extensions": moth_info.lifespan_extensions,
                "is_breeding": moth_info.is_breeding,
                "breeding_start_time": moth_info.breeding_start_time,
                "generation": moth_info.generation
            }
        return result

def main():
    """Main function to run the moth controller"""
    controller = MothController()
    
    try:
        if not controller.start():
            print("Failed to start Moth Controller")
            return
        
        print("Moth Controller is running...")
        print("Commands:")
        print("  status - Show moth status")
        print("  list - List all moths")
        print("  kill <moth_id> - Kill a specific moth")
        print("  mate <moth_id1> <moth_id2> - Mate two moths")
        print("  quit - Exit the controller")
        
        while True:
            try:
                command = input("\n> ").strip().lower()
                
                if command == "quit" or command == "exit":
                    break
                elif command == "status":
                    status = controller.get_moth_status()
                    print(f"Status: {json.dumps(status, indent=2)}")
                elif command == "list":
                    moths = controller.list_moths()
                    print(f"Moths: {json.dumps(moths, indent=2)}")
                elif command.startswith("kill "):
                    moth_id = command.split(" ", 1)[1]
                    success = controller.force_kill_moth(moth_id)
                    print(f"Kill command sent: {'Success' if success else 'Failed'}")
                elif command.startswith("mate "):
                    parts = command.split(" ")
                    if len(parts) == 3:
                        moth_id1, moth_id2 = parts[1], parts[2]
                        success = controller.mate_moths(moth_id1, moth_id2)
                        print(f"Mate command sent: {'Success' if success else 'Failed'}")
                    else:
                        print("Usage: mate <moth_id1> <moth_id2>")
                else:
                    print("Unknown command")
                    
            except EOFError:
                break
            except KeyboardInterrupt:
                break
    
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        controller.stop()

if __name__ == "__main__":
    main()
