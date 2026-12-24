# Security

[中文](SECURITY.cn.md)

Run trusted inputs on a dedicated test system. The launcher exposes GPU devices and mounts native libraries. Hooks execute in the application process. Binary analysis, translation and JIT compilation process complex inputs. NBAssembler supports embedded Python. Do not use this project as a sandbox or a multi-tenant service boundary.

Keep writable translation caches scoped to trusted users and workloads. A digest can detect corruption but does not authenticate a cache entry. Setup scripts download packages and execute build tools. Review the pinned manifests and never bypass a failed checksum.

## Reporting

Use GitHub private vulnerability reporting if enabled, or contact the owner privately through a channel listed on their profile. If neither is available, open a minimal issue asking for a private contact without disclosing the vulnerability. Include affected revisions, environment and impact in the private report. Remove credentials, private paths, model data and proprietary binaries.

Only the current development branch is maintained. There is no guaranteed response time. Hosted CI must not execute untrusted pull requests on a contributor's GPU host.
