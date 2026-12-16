# Optional external Commander race scene

The 207 MiB Commander race scene `characters/races/commander/video.blend` is excluded from the eligible Git history because it exceeds the repository's binary size limit. It is optional; ordinary work in a fresh clone does not require it. If you have an independently preserved copy, restore it to a fresh ignored location for local use. Do not write it over a tracked file or an existing local copy.

## Restore a supplied copy safely

Run these commands from the repository root. The input file is an externally preserved scene placed at `dist/external/commander-video.blend`. `dist/` and `restored/` are ignored. Creating the destination directory without `-p` ensures the restore stops if that location already exists; the copy command also refuses to replace any existing destination.

```sh
mkdir -p restored && mkdir restored/commander-scene &&
  cp --no-clobber dist/external/commander-video.blend \
  restored/commander-scene/video.blend
```

Open `restored/commander-scene/video.blend` in Blender. This restores only a fresh working copy under this repository's root. It does not modify `characters/races/` or depend on a ZIP, GitHub release, network access or the original workspace layout. If either command reports an existing path, choose a different fresh directory under ignored `restored/`.

The former source-relative file was `tmp/3d/races/commander/video.blend`; that old path describes where it originated and is not a destination in this standalone repository. Do not copy into that location or overwrite the imported sources.

## Revision recovery

All eligible current race media and scenes have stable paths in Git. Inspect and recover those with `git log -- <path>` and `git show COMMIT:<path> > <fresh-output-path>`. Record edits to tracked files with `python3 scripts/record_revision.py <path>`, then run `python3 scripts/import_sources.py --verify` and `python3 scripts/record_revision.py --verify-history` before committing.

The original is 217,448,017 bytes. SHA-256: `f548c101d1ee0077b66e2ce1468aa74fd24fe03fcc251edc86c3997084f5c699`. Verify the local copy with `(cd dist/external && sha256sum -c SHA256SUMS)`.
