import os
import shutil
import datetime

# --- Configuration ---
KEEP_FILES = {
    "src/__init__.py",
    "src/config.py",
    "src/model.py",
    "src/dataset.py",
    "src/utils.py",
    "main.py",
    "requirements.txt",
    "README.md",
}

KEEP_DIRS_RECURSIVE = {
    "docs",
    "figure",
}

# Special handling: Keep folder but empty content
EMPTY_DIRS = {
    "data/cif",
}

PROTECTED_ITEMS = {
    ".git",
    ".gitignore",
    "reset_and_archive.py",
    "archive",
    ".venv",
    ".gemini", # Agent artifact dir
}

ARCHIVE_ROOT = "archive"

def get_archive_path(relative_path):
    """
    Generates a destination path in the archive.
    If file exists, appends a timestamp.
    """
    base_dest = os.path.join(ARCHIVE_ROOT, relative_path)
    if not os.path.exists(base_dest):
        return base_dest
    
    # Collision handling
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    root, ext = os.path.splitext(base_dest)
    return f"{root}_backup_{timestamp}{ext}"

def move_to_archive(src_path, relative_path):
    """Moves a file or dir to the archive directory."""
    dest_path = get_archive_path(relative_path)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    try:
        shutil.move(src_path, dest_path)
        print(f"Archived: {src_path} -> {dest_path}")
    except Exception as e:
        print(f"Error moving {src_path}: {e}")

def should_keep(relative_path, is_dir=False):
    """
    Determines if a file/dir should be kept in place.
    """
    # 1. Protected items (Root level only for simplicity, or specific paths)
    if relative_path in PROTECTED_ITEMS:
        return True
    
    # 2. Recursive Keep Dirs
    # If path starts with any of KEEP_DIRS_RECURSIVE
    for k_dir in KEEP_DIRS_RECURSIVE:
        if relative_path == k_dir or relative_path.startswith(k_dir + os.sep):
            return True
            
    # 3. Empty Dirs (Keep the folder itself, but contents might be processed later)
    # If it matches exactly an EMPTY_DIRS, keep it.
    if relative_path in EMPTY_DIRS:
        return True
    # Note: Contents of EMPTY_DIRS are strictly NOT matched here unless implicitly handled.
    # We want to archive contents of data/cif. 
    # So if path is data/cif/foo.cif, it should return FALSE.
    # If path is data/cif (the folder), it returns TRUE.
    
    # 4. Exact File Match
    if relative_path in KEEP_FILES:
        return True
        
    # 5. Check if it is a parent directory of any kept file
    # This ensures 'src' and 'data' are visited.
    # relative_path (e.g. "src") should match start of "src/model.py"
    # Append separator to ensure directory match
    rel_sep = relative_path + os.sep
    
    for kf in KEEP_FILES:
        if kf.startswith(rel_sep):
            return True
            
    for kd in KEEP_DIRS_RECURSIVE:
        if kd.startswith(rel_sep):
            return True
            
    for ed in EMPTY_DIRS:
        if ed.startswith(rel_sep):
            return True
    
    return False

def process_directory(current_dir, relative_root=""):
    """
    Recursively process directory.
    """
    # Check if this directory itself should be archival-root moved?
    # No, we assume this script runs at root and we scan items.
    
    items = os.listdir(current_dir)
    
    for item in items:
        full_path = os.path.join(current_dir, item)
        rel_path = os.path.join(relative_root, item) if relative_root else item
        
        # Skip archive dir itself to avoid recursion loop
        if rel_path == ARCHIVE_ROOT:
            continue
            
        if rel_path in PROTECTED_ITEMS:
            continue

        if os.path.isfile(full_path):
            if not should_keep(rel_path):
                move_to_archive(full_path, rel_path)
        
        elif os.path.isdir(full_path):
            # Special case: data/cif
            # If this IS data/cif, we want to clear contents.
            # But 'should_keep' returns True for data/cif.
            # So we recurse into it.
            
            # Logic:
            # If dir is in KEEP_DIRS_RECURSIVE: keep it and content (Stop recursion? No, content implied kept).
            # Actually, if logic says keep recursive, we theoretically don't need to check children, 
            # BUT standard logic 'should_keep' handles children checking?
            # My 'should_keep' checks startswith. So children of docs/ will return True.
            
            if should_keep(rel_path, is_dir=True):
                # It is a kept directory (e.g. src, docs, data/cif)
                # Recurse to clean up inside if necessary (e.g. src has unwanted files, data/cif must be emptied)
                
                # If it's in EMPTY_DIRS (data/cif), we recurse but children won't match KEEP_FILES, so they go.
                # If it's in KEEP_DIRS_RECURSIVE, children match startswith, so they stay.
                # If it's 'src', it is NOT in KEEP_DIRS_RECURSIVE, so children strictly checked against KEEP_FILES.
                
                # Check if it IS an empty_dir target
                if rel_path in EMPTY_DIRS:
                    # Clean contents
                    sub_items = os.listdir(full_path)
                    for sub in sub_items:
                        sub_full = os.path.join(full_path, sub)
                        sub_rel = os.path.join(rel_path, sub)
                        move_to_archive(sub_full, sub_rel)
                else:
                    # Normal recursion (src, data, etc)
                    process_directory(full_path, rel_path)
            
            else:
                # Directory is NOT kept (e.g. old_stuff/). Archive it wholesale.
                move_to_archive(full_path, rel_path)

def main():
    print(f"Starting Reset & Archive...")
    print(f"Archive Root: {os.path.abspath(ARCHIVE_ROOT)}")
    
    current_dir = os.getcwd()
    os.makedirs(ARCHIVE_ROOT, exist_ok=True)
    
    process_directory(current_dir)
    
    print("Reset complete.")
    
    # Final cleanup of empty dirs if needed? 
    # e.g. if src/ becomes empty (unlikely given keep list).

if __name__ == "__main__":
    main()
