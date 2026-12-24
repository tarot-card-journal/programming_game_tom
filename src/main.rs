use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use std::collections::{HashMap, HashSet, VecDeque};

const GRID_W: i32 = 20;
const GRID_H: i32 = 15;
const START: GridPos = GridPos { x: 5, y: 5 };
const NUM_WORKERS: usize = 10;
// A worker whose movement intent is blocked this many ticks in a row gives
// up — its carried energy spills onto its last tile and the entity
// despawns. Only blocked Move / NavigateTo steps increment the counter;
// Wait, Pickup, Drop, and ticks where NavigateTo finds no plan leave it
// alone. The counter resets on any successful step, so productive workers
// never die.
const MAX_BUMPS: u32 = 10;
// Ticks between a worker's death and a fresh replacement appearing at START.
// Each death queues an independent timer — multiple deaths build in parallel.
const RESPAWN_DELAY_TICKS: u64 = 10;
// Per-worker per-tick chance (out of 100) of spontaneously exploding. Forces
// regular deaths so respawn + UI behavior gets exercised during normal play.
const EXPLOSION_CHANCE_PERCENT: u32 = 1;
// A freshly-built worker is immune to the explosion roll for this many ticks
// so it gets a chance to do something before potentially dying. Matched to
// RESPAWN_DELAY_TICKS — same scale as the build window itself.
const EXPLOSION_GRACE_TICKS: u64 = RESPAWN_DELAY_TICKS;
// Candidate offsets from START at Manhattan distance 2. Printers land on the
// first passable, unused offset so the build happens near the base instead
// of at the death tile. Order is the visual ring clockwise starting north.
const BUILD_PAD_OFFSETS: [(i32, i32); 8] = [
    (0, -2),
    (1, -1),
    (2, 0),
    (1, 1),
    (0, 2),
    (-1, 1),
    (-2, 0),
    (-1, -1),
];
const CARDINAL_DIRS: [Direction; 4] = [
    Direction::North,
    Direction::South,
    Direction::East,
    Direction::West,
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Direction {
    North,
    South,
    East,
    West,
}

impl Direction {
    fn delta(self) -> (i32, i32) {
        // Camera looks toward -Z from a +Z vantage point, so -Z appears at
        // the top of the screen. North is "up on screen / away from player",
        // which is -Z in world == -Y on the grid.
        match self {
            Direction::North => (0, -1),
            Direction::South => (0, 1),
            Direction::East => (1, 0),
            Direction::West => (-1, 0),
        }
    }

    // Yaw that makes Bevy's default forward (-Z) align with this world direction.
    fn yaw(self) -> f32 {
        use std::f32::consts::{FRAC_PI_2, PI};
        match self {
            Direction::North => 0.0,
            Direction::South => PI,
            Direction::East => -FRAC_PI_2,
            Direction::West => FRAC_PI_2,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NavQualifier {
    Closest,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Target {
    Resource(ResourceKind),
    Base,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    Move(Direction),
    Wait,
    // None = pick any resource on the tile; Some(kind) = filter by kind.
    Pickup(Option<ResourceKind>),
    Drop,
    NavigateTo(NavQualifier, Target),
}

// Per-tick tile lock key. Each (GridPos, TileAction) pair can be acquired at
// most once per tick — the first worker to try wins. Generalises "two
// workers can't both pickup from the same tile this tick" to anything else
// that needs the same uniqueness later (combat, building, etc.).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum TileAction {
    Pickup,
}

// Collectible resource kinds. #[repr(usize)] so `kind as usize` indexes the
// per-kind arrays on Inventory and Base — keeps pickup/drop allocation-free
// and avoids parallel `if let` branches per resource type.
#[repr(usize)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ResourceKind {
    Energy = 0,
    Grass = 1,
    Wood = 2,
}

impl ResourceKind {
    // ALL is the single source of truth for the kind list; COUNT derives
    // from it so the two can't drift if a new variant is added.
    const ALL: [Self; 3] = [Self::Energy, Self::Grass, Self::Wood];
    const COUNT: usize = Self::ALL.len();

    fn label(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Grass => "grass",
            Self::Wood => "wood",
        }
    }

    fn from_token(token: &str) -> Option<ResourceKind> {
        match token {
            "energy" => Some(Self::Energy),
            "grass" => Some(Self::Grass),
            "wood" => Some(Self::Wood),
            _ => None,
        }
    }

    // Per-kind material parameters. Kept here (rather than positionally in
    // ResourceAssets::build) so the kind → material mapping is checked by
    // match exhaustiveness — adding a new variant forces a deliberate choice
    // instead of silently shifting which color belongs to which kind.
    fn material_spec(self) -> StandardMaterial {
        match self {
            Self::Energy => StandardMaterial {
                base_color: Color::srgb(1.0, 0.85, 0.15),
                emissive: LinearRgba::new(0.9, 0.65, 0.1, 1.0),
                perceptual_roughness: 0.3,
                metallic: 0.2,
                ..default()
            },
            Self::Grass => StandardMaterial {
                base_color: Color::srgb(0.35, 0.78, 0.30),
                emissive: LinearRgba::new(0.04, 0.10, 0.03, 1.0),
                perceptual_roughness: 0.85,
                ..default()
            },
            Self::Wood => StandardMaterial {
                base_color: Color::srgb(0.42, 0.27, 0.13),
                perceptual_roughness: 0.9,
                ..default()
            },
        }
    }

    // Per-kind mesh shape, ground-level Y, and base Z-rotation. Same rationale
    // as material_spec — match arms keep kind → look correspondence explicit.
    fn visual_spec(self) -> ResourceVisualSpec {
        use std::f32::consts::FRAC_PI_4;
        match self {
            Self::Energy => ResourceVisualSpec {
                mesh_size: Vec3::splat(0.32),
                y: 0.35,
                rotation_y: FRAC_PI_4,
            },
            Self::Grass => ResourceVisualSpec {
                mesh_size: Vec3::new(0.5, 0.18, 0.5),
                y: 0.14,
                rotation_y: 0.0,
            },
            Self::Wood => ResourceVisualSpec {
                mesh_size: Vec3::new(0.6, 0.22, 0.22),
                y: 0.16,
                rotation_y: 0.0,
            },
        }
    }
}

struct ResourceVisualSpec {
    mesh_size: Vec3,
    y: f32,
    rotation_y: f32,
}

#[derive(Component, Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct GridPos {
    x: i32,
    y: i32,
}

#[repr(usize)]
#[derive(Copy, Clone, Debug)]
enum Terrain {
    Grass = 0,
    Dirt = 1,
    Stone = 2,
    Water = 3,
    Wall = 4,
}

impl Terrain {
    const ALL: [Terrain; 5] = [
        Terrain::Grass,
        Terrain::Dirt,
        Terrain::Stone,
        Terrain::Water,
        Terrain::Wall,
    ];

    fn passable(self) -> bool {
        matches!(self, Terrain::Grass | Terrain::Dirt | Terrain::Stone)
    }

    // Map an elevation value in [0, 1] to a terrain band. Bands are tuned for
    // value-noise's central-bias distribution, not uniform — the extreme tails
    // (water, wall) are intentionally narrow.
    fn from_elevation(n: f32) -> Terrain {
        if n < 0.30 {
            Terrain::Water
        } else if n < 0.42 {
            Terrain::Dirt
        } else if n < 0.70 {
            Terrain::Grass
        } else if n < 0.84 {
            Terrain::Stone
        } else {
            Terrain::Wall
        }
    }

    fn color(self) -> Color {
        match self {
            Terrain::Grass => Color::srgb(0.20, 0.36, 0.22),
            Terrain::Dirt => Color::srgb(0.36, 0.26, 0.18),
            Terrain::Stone => Color::srgb(0.45, 0.46, 0.50),
            Terrain::Water => Color::srgb(0.10, 0.28, 0.55),
            Terrain::Wall => Color::srgb(0.16, 0.14, 0.12),
        }
    }
}

#[derive(Resource)]
struct World {
    tiles: Vec<Terrain>,
}

impl World {
    fn idx(x: i32, y: i32) -> usize {
        (y * GRID_W + x) as usize
    }

    fn get(&self, x: i32, y: i32) -> Option<Terrain> {
        if !(0..GRID_W).contains(&x) || !(0..GRID_H).contains(&y) {
            return None;
        }
        Some(self.tiles[Self::idx(x, y)])
    }

    fn generate() -> Self {
        let mut tiles = vec![Terrain::Grass; (GRID_W * GRID_H) as usize];
        for y in 0..GRID_H {
            for x in 0..GRID_W {
                tiles[Self::idx(x, y)] = Terrain::from_elevation(value_noise(x, y));
            }
        }
        // Guarantee worker's starting cell is walkable.
        tiles[Self::idx(START.x, START.y)] = Terrain::Grass;
        let mut world = Self { tiles };
        world.ensure_connected();
        world
    }

    // Carve dirt paths until every passable cell is reachable from START.
    // Each pass flood-fills from START, picks any stranded passable cell,
    // and L-carves toward the nearest reachable cell — barrier tiles along
    // the way become Dirt; passable tiles are left alone.
    fn ensure_connected(&mut self) {
        loop {
            let reachable = self.flood_from(START.x, START.y);
            let stranded = (0..GRID_H)
                .flat_map(|y| (0..GRID_W).map(move |x| (x, y)))
                .find(|&(x, y)| {
                    self.tiles[Self::idx(x, y)].passable() && !reachable[Self::idx(x, y)]
                });
            let Some((sx, sy)) = stranded else { return };

            let (tx, ty) = (0..GRID_H)
                .flat_map(|y| (0..GRID_W).map(move |x| (x, y)))
                .filter(|&(x, y)| reachable[Self::idx(x, y)])
                .min_by_key(|&(x, y)| (x - sx).abs() + (y - sy).abs())
                .expect("START is always reachable");
            self.carve(sx, sy, tx, ty);
        }
    }

    fn flood_from(&self, sx: i32, sy: i32) -> Vec<bool> {
        let mut visited = vec![false; (GRID_W * GRID_H) as usize];
        let mut stack = vec![(sx, sy)];
        while let Some((x, y)) = stack.pop() {
            if !(0..GRID_W).contains(&x) || !(0..GRID_H).contains(&y) {
                continue;
            }
            let i = Self::idx(x, y);
            if visited[i] || !self.tiles[i].passable() {
                continue;
            }
            visited[i] = true;
            stack.extend_from_slice(&[(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]);
        }
        visited
    }

    fn carve(&mut self, mut x: i32, mut y: i32, tx: i32, ty: i32) {
        while (x, y) != (tx, ty) {
            let i = Self::idx(x, y);
            if !self.tiles[i].passable() {
                self.tiles[i] = Terrain::Dirt;
            }
            if x != tx {
                x += (tx - x).signum();
            } else {
                y += (ty - y).signum();
            }
        }
    }
}

// Deterministic 2D hash so terrain is identical across runs without an RNG dep.
fn tile_hash(x: i32, y: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    h
}

// Bilinear-interpolated value noise. tile_hash is sampled on a coarse lattice
// (one sample every NOISE_CELL grid cells), then interpolated with smoothstep
// easing so neighboring tiles get similar values and terrain forms clusters.
// Returns a value in [0, 1].
fn value_noise(x: i32, y: i32) -> f32 {
    const NOISE_CELL: f32 = 4.5;
    let fx = x as f32 / NOISE_CELL;
    let fy = y as f32 / NOISE_CELL;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = smoothstep(fx - x0 as f32);
    let ty = smoothstep(fy - y0 as f32);
    let v00 = lattice_value(x0, y0);
    let v10 = lattice_value(x0 + 1, y0);
    let v01 = lattice_value(x0, y0 + 1);
    let v11 = lattice_value(x0 + 1, y0 + 1);
    let a = v00 * (1.0 - tx) + v10 * tx;
    let b = v01 * (1.0 - tx) + v11 * tx;
    a * (1.0 - ty) + b * ty
}

fn lattice_value(ix: i32, iy: i32) -> f32 {
    tile_hash(ix, iy) as f32 / u32::MAX as f32
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[derive(Component, Default)]
struct Program {
    instructions: Vec<Action>,
    pc: usize,
}

#[derive(Component)]
struct Worker;

// Named ResourceNode (not Resource) to avoid shadowing bevy::prelude::Resource,
// and to mirror the original EnergyNode component this generalizes.
#[derive(Component, Copy, Clone)]
struct ResourceNode {
    kind: ResourceKind,
}

// One of the worker's carry-indicator child entities. The usize is the queue
// index this slot mirrors (0 = oldest, 1 = newest).
#[derive(Component, Copy, Clone)]
struct CarrySlot(usize);

// Local-Y position of each carry slot above the worker. Array length is tied
// to Inventory::CAPACITY so a capacity change is a compile error here, not a
// silently-missing slot at runtime.
const CARRY_SLOT_Y: [f32; Inventory::CAPACITY] = [0.55, 0.85];

// FIFO queue of carried resources, bounded to CAPACITY. On overflow, `push`
// returns the evicted oldest entry to the caller — step_workers' Pickup arm
// respawns it onto the worker's tile as a fresh ResourceNode so it remains
// collectible.
#[derive(Component, Default)]
struct Inventory {
    queue: VecDeque<ResourceKind>,
}

impl Inventory {
    const CAPACITY: usize = 2;

    fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    // Push `kind` onto the back of the queue. Returns the kind that was
    // evicted from the front, if the queue was already at capacity, so callers
    // can decide what to do with it (e.g. respawn it onto the worker's tile).
    fn push(&mut self, kind: ResourceKind) -> Option<ResourceKind> {
        self.queue.push_back(kind);
        if self.queue.len() > Self::CAPACITY {
            self.queue.pop_front()
        } else {
            None
        }
    }

    fn drain_into(&mut self, counts: &mut [u32; ResourceKind::COUNT]) {
        while let Some(k) = self.queue.pop_front() {
            counts[k as usize] += 1;
        }
    }
}

// Tally of consecutive ticks where a movement intent (Move or NavigateTo
// step) was blocked. Non-moving instructions (Wait/Pickup/Drop) and ticks
// where NavigateTo has no plan don't change the counter. Reset to 0 on any
// successful step. When this reaches `MAX_BUMPS` the worker despawns and
// spills its inventory at its current tile.
#[derive(Component, Default, Debug, Clone, Copy)]
struct BumpCount(u32);

// Absolute tick when this worker first spawned. should_explode uses this
// for an EXPLOSION_GRACE_TICKS immunity so a freshly-built worker can't be
// destroyed the same tick (or shortly after) it appears.
#[derive(Component, Copy, Clone)]
struct SpawnedAt(u64);

#[derive(Component, Default)]
struct Base {
    stored: [u32; ResourceKind::COUNT],
}

// Cached navigation plan. While `plan` is non-empty, NavigateTo holds the pc
// and consumes one step per tick. Plan is recomputed lazily whenever it's
// empty at the start of a NavigateTo execution.
//
// `reserved_tile` is the tile this worker has reserved while pathing toward
// a resource. step_workers consults every worker's claim before picking a
// fresh target so two workers don't converge on the same node. A claim is
// set only when navigate_to(resource) computes a non-empty path — if the
// worker is already standing on the target tile no claim is needed (the
// next Pickup fires immediately). The claim is released when the worker
// picks up at the reserved tile, re-plans navigate_to, or the program is
// recompiled.
#[derive(Component, Default)]
struct NavState {
    plan: VecDeque<Direction>,
    reserved_tile: Option<GridPos>,
}

// Visual interpolation. prev is the world position at the previous fixed tick;
// current is the world position at the latest fixed tick. The Update system
// lerps Transform between them using Time<Fixed>::overstep_fraction().
#[derive(Component, Copy, Clone)]
struct MoveAnim {
    prev: Vec3,
    current: Vec3,
}

// Yaw (radians) of the worker around the Y axis. Default forward is -Z, so
// yaw=0 faces South (-Z world), and rotation is CCW looking from +Y.
#[derive(Component, Copy, Clone)]
struct Facing {
    prev_yaw: f32,
    current_yaw: f32,
}

#[derive(Component)]
struct OrbitCamera {
    focus: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
}

impl OrbitCamera {
    fn transform(&self) -> Transform {
        let cos_p = self.pitch.cos();
        let pos = self.focus
            + Vec3::new(
                self.distance * self.yaw.sin() * cos_p,
                self.distance * self.pitch.sin(),
                self.distance * self.yaw.cos() * cos_p,
            );
        Transform::from_translation(pos).looking_at(self.focus, Vec3::Y)
    }
}

// Shared per-kind rendering bundle (mesh + material + ground placement). Used
// by the world-scatter loop, the eviction-respawn path in step_workers, and
// the carry indicator on each worker — one source of truth so a respawned
// resource matches its original visual exactly.
struct ResourceVisual {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    y: f32,
    rotation: Quat,
}

#[derive(Resource)]
struct ResourceAssets {
    visuals: [ResourceVisual; ResourceKind::COUNT],
}

impl ResourceAssets {
    fn build(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        Self {
            visuals: ResourceKind::ALL.map(|kind| {
                let spec = kind.visual_spec();
                ResourceVisual {
                    mesh: meshes.add(Cuboid::from_size(spec.mesh_size)),
                    material: materials.add(kind.material_spec()),
                    y: spec.y,
                    rotation: Quat::from_rotation_y(spec.rotation_y),
                }
            }),
        }
    }

    fn visual(&self, kind: ResourceKind) -> &ResourceVisual {
        &self.visuals[kind as usize]
    }

    fn material_for(&self, kind: ResourceKind) -> Handle<StandardMaterial> {
        self.visual(kind).material.clone()
    }
}

// Spawn a resource node at the given grid position using the shared visual.
// Used both during initial world scatter and when an inventory overflow
// evicts a resource back to the worker's tile.
fn spawn_resource_node(
    commands: &mut Commands,
    assets: &ResourceAssets,
    kind: ResourceKind,
    pos: GridPos,
) {
    let v = assets.visual(kind);
    let (x, z) = grid_to_world(pos.x, pos.y);
    commands.spawn((
        ResourceNode { kind },
        pos,
        Mesh3d(v.mesh.clone()),
        MeshMaterial3d(v.material.clone()),
        Transform::from_xyz(x, v.y, z).with_rotation(v.rotation),
    ));
}

#[derive(Resource, Default)]
struct Tick(u64);

// Each pending build is its own entity carrying a due tick. respawn_workers
// queries Printers, despawns those whose due tick has arrived, and spawns a
// real Worker for each. Multiple deaths build in parallel — one Printer per
// queued worker. Replaces the older `RespawnQueue` resource so visual and
// state share a single source of truth.
#[derive(Component, Copy, Clone)]
struct Printer {
    due_tick: u64,
}

// Visible aftermath of a worker death. The tile is treated as blocked
// (added to step_workers' occupied set + BFS blocked set) until
// `clear_at`, after which `clear_explosions` despawns the entity.
#[derive(Component, Copy, Clone)]
struct Explosion {
    clear_at: u64,
}

// Per-tick percent chance a worker spontaneously explodes. Defaults to
// EXPLOSION_CHANCE_PERCENT in the live app; tests insert this resource at 0
// to disable randomness, or at 100 to force every tick.
#[derive(Resource, Copy, Clone)]
struct ExplosionChance(u32);

impl Default for ExplosionChance {
    fn default() -> Self {
        Self(EXPLOSION_CHANCE_PERCENT)
    }
}

// Serial build pipeline: at most one Printer exists at a time. Every death
// increments BuildQueue.pending; advance_build_queue spawns the next Printer
// once the slot is open (no active Printer left from the previous build).
#[derive(Resource, Default)]
struct BuildQueue {
    pending: u32,
}

#[derive(Resource)]
struct Editor {
    source: String,
    status: String,
    // Last successfully compiled program. Respawn_workers reads this so a
    // worker that dies after the player edited the script comes back with
    // the current version.
    compiled_program: Vec<Action>,
}

const DEFAULT_PROGRAM: &str = "\
# Gather energy, grass, and wood, then deliver them home.
# Comments start with '#'. One instruction per line.
# `pickup(kind)` filters by kind — useful when tiles overlap.
navigate_to(closest, energy)
pickup(energy)
navigate_to(closest, grass)
pickup(grass)
navigate_to(closest, wood)
pickup(wood)
navigate_to(closest, base)
drop
";

impl Default for Editor {
    fn default() -> Self {
        Self {
            source: DEFAULT_PROGRAM.into(),
            status: "Compile a program to load it onto the worker.".into(),
            // DEFAULT_PROGRAM is hand-authored and known to parse — falling
            // back to an empty Vec if it ever doesn't keeps Editor::default()
            // infallible.
            compiled_program: parse_program(DEFAULT_PROGRAM).unwrap_or_default(),
        }
    }
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Programming Game".into(),
                resolution: (1100u32, 750u32).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        .insert_resource(ClearColor(Color::srgb(0.05, 0.06, 0.09)))
        .insert_resource(Tick::default())
        .insert_resource(Editor::default())
        .insert_resource(ExplosionChance::default())
        .insert_resource(BuildQueue::default())
        .insert_resource(Time::<Fixed>::from_hz(4.0))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                orbit_camera_input,
                interpolate_transforms,
                spin_energy,
                update_carry_display,
                animate_explosions,
                animate_printers,
            ),
        )
        .add_systems(EguiPrimaryContextPass, editor_ui)
        .add_systems(
            FixedUpdate,
            (
                advance_tick,
                snapshot_anim_state,
                step_workers,
                respawn_workers,
                advance_build_queue,
                clear_explosions,
                sync_anim_current,
            )
                .chain(),
        )
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Angled top-down camera looking at grid center.
    let orbit = OrbitCamera {
        focus: Vec3::ZERO,
        distance: 22.0,
        yaw: 0.0,
        pitch: 0.85,
    };
    commands.spawn((
        Camera3d::default(),
        orbit.transform(),
        orbit,
        AmbientLight {
            color: Color::srgb(0.75, 0.78, 0.92),
            brightness: 250.0,
            ..default()
        },
    ));

    // Sun.
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(6.0, 14.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Terrain: generate world, pre-create one material per terrain type, then
    // spawn tiles. Walls use a taller mesh; water sits slightly recessed.
    let world = World::generate();
    let slab_mesh = meshes.add(Cuboid::new(0.96, 0.1, 0.96));
    let wall_mesh = meshes.add(Cuboid::new(0.96, 0.7, 0.96));
    let term_mats: [Handle<StandardMaterial>; 5] = std::array::from_fn(|i| {
        let t = Terrain::ALL[i];
        materials.add(StandardMaterial {
            base_color: t.color(),
            perceptual_roughness: if matches!(t, Terrain::Water) { 0.3 } else { 0.9 },
            metallic: if matches!(t, Terrain::Stone) { 0.05 } else { 0.0 },
            ..default()
        })
    });

    for gx in 0..GRID_W {
        for gy in 0..GRID_H {
            let terrain = world.get(gx, gy).unwrap();
            let (x, z) = grid_to_world(gx, gy);
            let (mesh, y) = match terrain {
                Terrain::Wall => (wall_mesh.clone(), 0.35),
                Terrain::Water => (slab_mesh.clone(), -0.05),
                _ => (slab_mesh.clone(), 0.0),
            };
            commands.spawn((
                Mesh3d(mesh),
                MeshMaterial3d(term_mats[terrain as usize].clone()),
                Transform::from_xyz(x, y, z),
            ));
        }
    }

    // Per-kind world-scatter rates. Visuals come from ResourceAssets; only
    // the placement tuning (salt + chance) lives here, since respawned
    // resources don't go through a placement roll.
    //
    // Salts are arbitrary 32-bit constants; the originals are the two halves
    // of 0x9E3779B9 (golden-ratio mix used by xorshift) for energy. Grass and
    // wood use unrelated values to keep the three rolls decorrelated.
    let resource_assets = ResourceAssets::build(&mut meshes, &mut materials);
    let spawn_table: [(ResourceKind, i32, i32, u32); ResourceKind::COUNT] = [
        (ResourceKind::Energy, 0x9e37, 0x79b9, 8),
        (ResourceKind::Grass, 0x51a5, 0xb47c, 12),
        (ResourceKind::Wood, 0x2c8d, 0xe6f1, 8),
    ];

    // Track tiles that received any resource so worker spawn positions can
    // avoid them (otherwise a worker would trigger an instant pickup on tick
    // 1). A tile may appear here multiple times when kinds overlap — fine,
    // the HashSet de-dupes.
    let mut resource_positions: HashSet<GridPos> = HashSet::new();
    for gy in 0..GRID_H {
        for gx in 0..GRID_W {
            if (gx, gy) == (START.x, START.y) {
                continue;
            }
            if !matches!(world.get(gx, gy), Some(Terrain::Grass)) {
                continue;
            }
            for &(kind, salt_x, salt_y, chance) in &spawn_table {
                if tile_hash(gx ^ salt_x, gy ^ salt_y) % 100 < chance {
                    let pos = GridPos { x: gx, y: gy };
                    resource_positions.insert(pos);
                    spawn_resource_node(&mut commands, &resource_assets, kind, pos);
                }
            }
        }
    }

    // Stress-test cluster: pile energy onto every passable cell in the
    // lower-right of the map. ensure_connected guarantees the region is
    // reachable from START via a (typically narrow) carved corridor, so
    // workers all converge there and trigger the bump/re-plan/despawn
    // paths in normal play.
    for gy in 10..GRID_H {
        for gx in (GRID_W - 6)..GRID_W {
            let pos = GridPos { x: gx, y: gy };
            if pos == START {
                continue;
            }
            if !matches!(world.get(gx, gy), Some(t) if t.passable()) {
                continue;
            }
            if resource_positions.insert(pos) {
                spawn_resource_node(&mut commands, &resource_assets, ResourceKind::Energy, pos);
            }
        }
    }

    // Compute spawn cells before moving `world` into the ECS resource. Skip
    // tiles that already hold a resource so workers don't materialise on top
    // of one (which would trigger an instant pickup on tick 1).
    let worker_starts = worker_start_positions(&world, START, NUM_WORKERS, &resource_positions);
    commands.insert_resource(world);

    // Base — sits at the worker's start cell so home == origin.
    let (wx, wz) = grid_to_world(START.x, START.y);
    commands.spawn((
        Base::default(),
        START,
        Mesh3d(meshes.add(Cuboid::new(0.85, 0.14, 0.85))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.30, 0.55, 0.75),
            emissive: LinearRgba::new(0.05, 0.18, 0.30, 1.0),
            perceptual_roughness: 0.35,
            metallic: 0.4,
            ..default()
        })),
        Transform::from_xyz(wx, 0.07, wz),
    ));

    // Workers — share one mesh + material so adding more is cheap. The base
    // sits on START, so worker_start_positions hands back START itself first
    // and the remaining workers cluster outward over passable terrain.
    let initial = parse_program(DEFAULT_PROGRAM).unwrap_or_default();
    let initial_yaw = initial
        .iter()
        .find_map(|a| match a {
            Action::Move(d) => Some(d.yaw()),
            _ => None,
        })
        .unwrap_or(0.0);
    let assets = WorkerAssets {
        body_mesh: meshes.add(Cuboid::new(0.7, 0.7, 0.7)),
        body_mat: materials.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.75, 0.25),
            perceptual_roughness: 0.4,
            metallic: 0.1,
            ..default()
        }),
        nose_mesh: meshes.add(Cuboid::new(0.22, 0.22, 0.22)),
        nose_mat: materials.add(StandardMaterial {
            base_color: Color::srgb(0.15, 0.10, 0.05),
            perceptual_roughness: 0.6,
            ..default()
        }),
        // Carry-slot mesh is uniform across kinds; update_carry_display swaps
        // the material per slot from ResourceAssets each frame. Energy's
        // material is just a placeholder so the slot has a valid handle while
        // it's still hidden.
        slot_mesh: meshes.add(Cuboid::new(0.22, 0.22, 0.22)),
        slot_placeholder_mat: resource_assets.material_for(ResourceKind::Energy),
    };
    for grid_pos in worker_starts {
        spawn_worker(&mut commands, grid_pos, initial.clone(), initial_yaw, &assets, 0);
    }
    commands.insert_resource(assets);
    commands.insert_resource(resource_assets);
    commands.insert_resource(ExplosionAssets {
        mesh: meshes.add(Cuboid::new(0.9, 0.9, 0.9)),
        material: materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.45, 0.1),
            emissive: LinearRgba::new(2.0, 0.9, 0.2, 1.0),
            perceptual_roughness: 0.4,
            ..default()
        }),
    });
    commands.insert_resource(PrinterAssets {
        mesh: meshes.add(Cuboid::new(0.7, 0.7, 0.7)),
        material: materials.add(StandardMaterial {
            base_color: Color::srgb(0.25, 0.55, 0.95),
            emissive: LinearRgba::new(0.2, 0.6, 1.8, 1.0),
            alpha_mode: AlphaMode::Blend,
            perceptual_roughness: 0.5,
            ..default()
        }),
    });
}

// Mesh/material handles shared across every worker spawn. Bundling them keeps
// spawn_worker's signature short and makes "one extra clone per worker" the
// obvious cost model. Lives as a Resource so respawn_workers can pull it
// when a death enqueues a fresh worker.
#[derive(Resource)]
struct WorkerAssets {
    body_mesh: Handle<Mesh>,
    body_mat: Handle<StandardMaterial>,
    nose_mesh: Handle<Mesh>,
    nose_mat: Handle<StandardMaterial>,
    slot_mesh: Handle<Mesh>,
    slot_placeholder_mat: Handle<StandardMaterial>,
}

// Mesh + emissive material for the explosion that lingers on a death tile.
#[derive(Resource)]
struct ExplosionAssets {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

// Mesh + emissive material for the printer placeholder that floats above the
// base while a worker is being built.
#[derive(Resource)]
struct PrinterAssets {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

fn spawn_worker(
    commands: &mut Commands,
    grid_pos: GridPos,
    program: Vec<Action>,
    initial_yaw: f32,
    assets: &WorkerAssets,
    spawned_at_tick: u64,
) {
    let (x, z) = grid_to_world(grid_pos.x, grid_pos.y);
    let world_pos = Vec3::new(x, 0.45, z);
    commands
        .spawn((
            Worker,
            grid_pos,
            Inventory::default(),
            NavState::default(),
            BumpCount::default(),
            SpawnedAt(spawned_at_tick),
            Program {
                instructions: program,
                pc: 0,
            },
            MoveAnim {
                prev: world_pos,
                current: world_pos,
            },
            Facing {
                prev_yaw: initial_yaw,
                current_yaw: initial_yaw,
            },
            Mesh3d(assets.body_mesh.clone()),
            MeshMaterial3d(assets.body_mat.clone()),
            Transform {
                translation: world_pos,
                rotation: Quat::from_rotation_y(initial_yaw),
                ..default()
            },
        ))
        .with_children(|p| {
            // Nose marker — sits just in front of the worker (local -Z face).
            p.spawn((
                Mesh3d(assets.nose_mesh.clone()),
                MeshMaterial3d(assets.nose_mat.clone()),
                Transform::from_xyz(0.0, 0.05, -0.45),
            ));
            // Carry-slot indicators above the worker. Hidden until the worker
            // picks something up; update_carry_display swaps the material and
            // visibility from the Inventory queue each frame.
            for (slot, &slot_y) in CARRY_SLOT_Y.iter().enumerate().take(Inventory::CAPACITY) {
                p.spawn((
                    CarrySlot(slot),
                    Mesh3d(assets.slot_mesh.clone()),
                    MeshMaterial3d(assets.slot_placeholder_mat.clone()),
                    Transform::from_xyz(0.0, slot_y, 0.0),
                    Visibility::Hidden,
                ));
            }
        });
}

// Shortest-arc lerp between two yaw angles (radians). Wraps the difference
// into [-π, π] so the rotation never takes the long way around.
fn lerp_yaw(prev: f32, current: f32, t: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let mut diff = current - prev;
    while diff > PI {
        diff -= TAU;
    }
    while diff < -PI {
        diff += TAU;
    }
    prev + diff * t
}

// Try to walk one cell. Returns the new position if the destination is in
// bounds and passable.
fn try_walk(world: &World, pos: GridPos, dir: Direction) -> Option<GridPos> {
    let (dx, dy) = dir.delta();
    let nx = pos.x + dx;
    let ny = pos.y + dy;
    if matches!(world.get(nx, ny), Some(t) if t.passable()) {
        Some(GridPos { x: nx, y: ny })
    } else {
        None
    }
}

// Face the given direction and try to walk one cell. Centralizes the canonical
// "one tick of motion" used by both Action::Move and the per-tick step of
// Action::NavigateTo, so future motion verbs can't drift apart. Returns
// `true` if the worker moved, `false` if blocked (by terrain or by another
// worker in `occupied`). Callers driving a cached path use the return value
// to decide whether to consume the planned step.
//
// `occupied` is the set of tiles currently held by *other* workers (plus the
// caller's own tile). If the destination is in the set the worker stays put
// — facing still updates so they visibly turn toward the blocker.
fn step_in_direction(
    world: &World,
    pos: &mut GridPos,
    facing: &mut Facing,
    dir: Direction,
    occupied: &mut HashSet<GridPos>,
) -> bool {
    facing.current_yaw = dir.yaw();
    let Some(new_pos) = try_walk(world, *pos, dir) else {
        return false;
    };
    if occupied.contains(&new_pos) {
        return false;
    }
    occupied.remove(pos);
    occupied.insert(new_pos);
    *pos = new_pos;
    true
}

// BFS from `start` over passable terrain, treating cells in `blocked` as
// impassable. Returns the path to the first cell satisfying `is_target` —
// also the closest such cell since BFS on unit-cost grids expands in order
// of distance. Returns None if no reachable target exists; returns
// Some(empty) if the start cell itself is a target. Pass `&HashSet::new()`
// when there are no dynamic obstacles to consider.
fn find_path(
    world: &World,
    start: GridPos,
    is_target: impl Fn(GridPos) -> bool,
    blocked: &HashSet<GridPos>,
) -> Option<VecDeque<Direction>> {
    if is_target(start) {
        return Some(VecDeque::new());
    }
    // None at the start cell means "no parent"; Some((prev, dir)) elsewhere
    // means "I was reached from prev by stepping `dir`."
    type Parents = HashMap<(i32, i32), Option<((i32, i32), Direction)>>;
    let mut came_from: Parents = HashMap::new();
    let mut queue: VecDeque<(i32, i32)> = VecDeque::new();
    queue.push_back((start.x, start.y));
    came_from.insert((start.x, start.y), None);

    while let Some((cx, cy)) = queue.pop_front() {
        for dir in CARDINAL_DIRS {
            let (dx, dy) = dir.delta();
            let nx = cx + dx;
            let ny = cy + dy;
            if came_from.contains_key(&(nx, ny)) {
                continue;
            }
            let Some(t) = world.get(nx, ny) else { continue };
            if !t.passable() {
                continue;
            }
            let cell = GridPos { x: nx, y: ny };
            if blocked.contains(&cell) {
                continue;
            }
            came_from.insert((nx, ny), Some(((cx, cy), dir)));
            if is_target(GridPos { x: nx, y: ny }) {
                let mut path = VecDeque::new();
                let mut cur = (nx, ny);
                // flatten() collapses both "missing entry" and "start cell" to
                // None, ending the walk at the root without a sentinel value.
                while let Some(((px, py), d)) = came_from.get(&cur).copied().flatten() {
                    path.push_front(d);
                    cur = (px, py);
                }
                return Some(path);
            }
            queue.push_back((nx, ny));
        }
    }
    None
}

// BFS outward from `start` over passable terrain, collecting up to `n` cells
// that aren't in `excluded`. Used at spawn time to lay out N workers in a
// connected cluster near the base without stacking them on the same tile or
// landing them on top of existing entities (e.g. energy nodes). BFS still
// expands *through* excluded cells, so the cluster can extend past them. If
// `start` is in `excluded` or not passable, or fewer than `n` eligible
// cells are reachable, the returned vector is correspondingly shorter.
fn worker_start_positions(
    world: &World,
    start: GridPos,
    n: usize,
    excluded: &HashSet<GridPos>,
) -> Vec<GridPos> {
    let mut out = Vec::with_capacity(n);
    if n == 0 || !matches!(world.get(start.x, start.y), Some(t) if t.passable()) {
        return out;
    }
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut queue: VecDeque<(i32, i32)> = VecDeque::new();
    queue.push_back((start.x, start.y));
    visited.insert((start.x, start.y));

    while let Some((cx, cy)) = queue.pop_front() {
        let cell = GridPos { x: cx, y: cy };
        if !excluded.contains(&cell) {
            out.push(cell);
            if out.len() == n {
                return out;
            }
        }
        for dir in CARDINAL_DIRS {
            let (dx, dy) = dir.delta();
            let nx = cx + dx;
            let ny = cy + dy;
            if visited.contains(&(nx, ny)) {
                continue;
            }
            let Some(t) = world.get(nx, ny) else { continue };
            if !t.passable() {
                continue;
            }
            visited.insert((nx, ny));
            queue.push_back((nx, ny));
        }
    }
    out
}

// Grid cell (gx, gy) maps to world (x, z). Y is up in 3D and reserved for height.
fn grid_to_world(gx: i32, gy: i32) -> (f32, f32) {
    let ox = -(GRID_W as f32) / 2.0 + 0.5;
    let oz = -(GRID_H as f32) / 2.0 + 0.5;
    (ox + gx as f32, oz + gy as f32)
}

fn parse_program(src: &str) -> Result<Vec<Action>, String> {
    let mut out = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let code = line.split('#').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        // Normalize paren/comma syntax to whitespace so navigate_to(closest,
        // energy) and navigate_to closest energy both parse the same way.
        let normalized = code
            .replace(['(', ')', ','], " ")
            .to_ascii_lowercase();
        let words: Vec<&str> = normalized.split_whitespace().collect();
        let action = match words.as_slice() {
            ["n"] | ["north"] | ["up"] => Action::Move(Direction::North),
            ["s"] | ["south"] | ["down"] => Action::Move(Direction::South),
            ["e"] | ["east"] | ["right"] => Action::Move(Direction::East),
            ["w"] | ["west"] | ["left"] => Action::Move(Direction::West),
            ["wait"] | ["noop"] => Action::Wait,
            ["pickup"] | ["grab"] | ["take"] => Action::Pickup(None),
            ["pickup", k] | ["grab", k] | ["take", k] => {
                let kind = ResourceKind::from_token(k).ok_or_else(|| {
                    format!("line {}: unknown resource kind '{}'", i + 1, k)
                })?;
                Action::Pickup(Some(kind))
            }
            ["drop"] | ["deposit"] | ["deliver"] => Action::Drop,
            [nav, q, t] if matches!(*nav, "navigate_to" | "goto" | "nav") => {
                let qualifier = match *q {
                    "closest" => NavQualifier::Closest,
                    other => {
                        return Err(format!(
                            "line {}: unknown nav qualifier '{}'",
                            i + 1,
                            other
                        ))
                    }
                };
                let target = if *t == "base" {
                    Target::Base
                } else if let Some(kind) = ResourceKind::from_token(t) {
                    Target::Resource(kind)
                } else {
                    return Err(format!("line {}: unknown nav target '{}'", i + 1, t));
                };
                Action::NavigateTo(qualifier, target)
            }
            _ => return Err(format!("line {}: unknown instruction '{}'", i + 1, code)),
        };
        out.push(action);
    }
    if out.is_empty() {
        return Err("program is empty".into());
    }
    Ok(out)
}

fn advance_tick(mut tick: ResMut<Tick>) {
    tick.0 = tick.0.wrapping_add(1);
}

// Finds Printer entities whose due tick has arrived, despawns each, and
// spawns a real Worker at the Printer's own tile. The new worker runs the
// editor's last-compiled program so script edits the player made between
// death and rebuild are respected.
fn respawn_workers(
    mut commands: Commands,
    tick: Res<Tick>,
    editor: Res<Editor>,
    worker_assets: Res<WorkerAssets>,
    printers: Query<(Entity, &Printer, &GridPos)>,
) {
    let initial_yaw = editor
        .compiled_program
        .iter()
        .find_map(|a| match a {
            Action::Move(d) => Some(d.yaw()),
            _ => None,
        })
        .unwrap_or(0.0);

    for (entity, p, pos) in &printers {
        if p.due_tick <= tick.0 {
            commands.entity(entity).despawn();
            spawn_worker(
                &mut commands,
                *pos,
                editor.compiled_program.clone(),
                initial_yaw,
                &worker_assets,
                tick.0,
            );
        }
    }
}

// Despawns Explosion entities whose lifetime has elapsed. Runs after
// step_workers so this tick's blocking semantics include the just-finished
// ones; the cleanup itself is a no-op on the simulation until next tick.
// Starts the next Printer when there's pending work and no active Printer
// already building. Runs after respawn_workers so a printer that just
// completed this tick frees the slot for the next one immediately.
fn advance_build_queue(
    mut commands: Commands,
    tick: Res<Tick>,
    world: Res<World>,
    printer_assets: Res<PrinterAssets>,
    mut queue: ResMut<BuildQueue>,
    printers: Query<&Printer>,
) {
    if queue.pending == 0 {
        return;
    }
    // Only printers with due_tick > tick.0 are still active — anything due
    // this tick was already despawned by respawn_workers earlier in the
    // chain (the despawn is queued but its semantic effect is "the slot is
    // open for a new Printer this tick").
    if printers.iter().any(|p| p.due_tick > tick.0) {
        return;
    }
    queue.pending -= 1;
    let pad = build_pad(&world);
    let (px, pz) = grid_to_world(pad.x, pad.y);
    commands.spawn((
        Printer {
            due_tick: tick.0 + RESPAWN_DELAY_TICKS,
        },
        pad,
        Mesh3d(printer_assets.mesh.clone()),
        MeshMaterial3d(printer_assets.material.clone()),
        Transform::from_xyz(px, 1.6, pz).with_scale(Vec3::splat(0.1)),
    ));
}

fn clear_explosions(
    mut commands: Commands,
    tick: Res<Tick>,
    explosions: Query<(Entity, &Explosion)>,
) {
    for (entity, ex) in &explosions {
        if ex.clear_at <= tick.0 {
            commands.entity(entity).despawn();
        }
    }
}

// Bevy's Query<Data, Filter> signatures are inherently nested; a type alias
// per system body would be more noise than the inline form. The arg count
// is similarly inherent — Bevy resolves system params positionally.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn step_workers(
    world: Res<World>,
    assets: Res<ResourceAssets>,
    explosion_assets: Res<ExplosionAssets>,
    tick: Res<Tick>,
    explosion_chance: Res<ExplosionChance>,
    mut build_queue: ResMut<BuildQueue>,
    mut commands: Commands,
    resource_q: Query<
        (Entity, &GridPos, &ResourceNode),
        (With<ResourceNode>, Without<Worker>, Without<Base>),
    >,
    mut base_q: Query<(&GridPos, &mut Base), (Without<Worker>, Without<ResourceNode>)>,
    explosion_q: Query<&GridPos, (With<Explosion>, Without<Worker>, Without<Base>, Without<Printer>)>,
    printer_q: Query<&GridPos, (With<Printer>, Without<Worker>, Without<Base>, Without<Explosion>)>,
    mut workers: Query<
        (
            Entity,
            &mut GridPos,
            &mut Program,
            &mut Facing,
            &mut Inventory,
            &mut NavState,
            Option<&mut BumpCount>,
            Option<&SpawnedAt>,
        ),
        (With<Worker>, Without<ResourceNode>, Without<Base>, Without<Explosion>, Without<Printer>),
    >,
) {
    // Tile actions taken so far this tick. The first worker to attempt a
    // (tile, action) wins and inserts the key; later workers see the lock
    // and skip. Today this stops two workers from both despawning the same
    // energy entity (and double-incrementing inventory) when they share a
    // tile — Bevy's commands are queued, so energy_q is otherwise stale.
    let mut tile_locks: HashSet<(GridPos, TileAction)> = HashSet::new();

    // Snapshot of every worker's outstanding resource-tile reservation. Each
    // worker planning a fresh navigate_to(resource) excludes tiles already
    // in this set, then inserts its own choice — so later workers in the
    // same tick see earlier workers' claims. Tile-only (not per-kind):
    // workers fan out even across kinds at the cost of slight over-restriction
    // on the rare grass+wood overlap.
    let mut resource_claims: HashSet<GridPos> = workers
        .iter()
        .filter_map(|(_, _, _, _, _, nav, _, _)| nav.reserved_tile)
        .collect();

    // Snapshot of currently occupied worker tiles. Each successful move
    // updates the set so later workers in this tick see fresh occupancy.
    // Stepping into an occupied tile is a no-op ("bump"); the worker still
    // turns to face the obstacle but doesn't move. Explosion + Printer
    // tiles are included here AND in BFS so plans route around them for
    // their RESPAWN_DELAY_TICKS lifetime — Printers block the cell where a
    // fresh worker is being built.
    let static_blockers: HashSet<GridPos> = explosion_q
        .iter()
        .copied()
        .chain(printer_q.iter().copied())
        .collect();
    let mut occupied: HashSet<GridPos> = workers
        .iter()
        .map(|(_, pos, _, _, _, _, _, _)| *pos)
        .chain(static_blockers.iter().copied())
        .collect();

    for (entity, mut pos, mut prog, mut facing, mut inv, mut nav, mut bumps, spawned_at) in
        &mut workers
    {
        // Random explosion: 1% chance per tick per worker. Forces deaths
        // to happen during normal play so respawn + UI keep getting
        // exercised. Same despawn-and-spill code path as the MAX_BUMPS
        // stuck-worker case, so worker tile, occupancy, claims all line up
        // for the rest of this tick — we just stop processing this worker.
        // Workers within the grace window are immune (see should_explode).
        let spawned_tick = spawned_at.copied().map(|s| s.0).unwrap_or(0);
        if should_explode(tick.0, entity.index_u32(), explosion_chance.0, spawned_tick) {
            occupied.remove(&*pos);
            despawn_with_spill(
                &mut commands,
                entity,
                *pos,
                &mut inv,
                &mut nav,
                &assets,
                &explosion_assets,
                &mut resource_claims,
                &mut build_queue,
                tick.0,
            );
            continue;
        }
        if prog.instructions.is_empty() {
            continue;
        }
        let action = prog.instructions[prog.pc];
        let mut advance_pc = true;
        // Per-tick movement bookkeeping. `moved` resets the bump counter
        // (the worker isn't stuck); `blocked` increments it (intent
        // foiled). Wait/Pickup/Drop set neither and leave the counter alone.
        let mut moved = false;
        let mut blocked = false;
        match action {
            Action::Move(dir) => {
                if step_in_direction(&world, &mut pos, &mut facing, dir, &mut occupied) {
                    moved = true;
                } else {
                    blocked = true;
                }
            }
            Action::Pickup(filter) => {
                // insert() returns true on first acquire, false if another
                // worker already claimed this tile-pickup this tick. Without
                // this, two workers on the same tile would both despawn the
                // same node (commands are queued, so resource_q is stale
                // until next tick).
                if tile_locks.insert((*pos, TileAction::Pickup)) {
                    // Grab one resource of the requested kind (or any kind
                    // if filter is None). If the queue is full, the evicted
                    // oldest item is dropped back onto the worker's tile as
                    // a fresh ResourceNode so it remains collectible.
                    let hit = resource_q.iter().find(|(_, rpos, res)| {
                        **rpos == *pos && filter.is_none_or(|want| res.kind == want)
                    });
                    if let Some((ent, _, res)) = hit {
                        commands.entity(ent).despawn();
                        if let Some(evicted) = inv.push(res.kind) {
                            spawn_resource_node(&mut commands, &assets, evicted, *pos);
                        }
                    }
                }
                // Clear the reservation only if it was for this tile —
                // we're done with it. We deliberately do NOT remove it
                // from `resource_claims` this tick: despawns are queued,
                // so resource_q still lists the just-consumed node, and
                // dropping the claim now would let other workers later
                // in this same tick re-target the stale tile. The claim
                // falls out naturally next tick when `resource_claims` is
                // rebuilt from (now-cleared) NavStates.
                if nav.reserved_tile == Some(*pos) {
                    nav.reserved_tile = None;
                }
            }
            Action::Drop => {
                if !inv.is_empty() {
                    for (bpos, mut base) in &mut base_q {
                        if *bpos == *pos {
                            inv.drain_into(&mut base.stored);
                            break;
                        }
                    }
                }
            }
            Action::Wait => {}
            Action::NavigateTo(_qualifier, target) => {
                // Closure shared by initial plan and bump re-plan. `claims`
                // and `blocked` are passed by ref each call so the closure
                // doesn't capture `resource_claims` (which we mutate around
                // these calls).
                let make_plan = |start: GridPos,
                                 claims: &HashSet<GridPos>,
                                 blocked: &HashSet<GridPos>| {
                    // HashSet (not Vec) so `is_target` in BFS is O(1); the
                    // dev-mode dense energy cluster + frequent re-plans
                    // make this contention-sensitive.
                    let targets: HashSet<GridPos> = match target {
                        Target::Resource(kind) => resource_q
                            .iter()
                            .filter(|(_, _, r)| r.kind == kind)
                            .map(|(_, p, _)| *p)
                            .filter(|p| !claims.contains(p))
                            .collect(),
                        Target::Base => base_q.iter().map(|(p, _)| *p).collect(),
                    };
                    find_path(&world, start, |p| targets.contains(&p), blocked)
                        .unwrap_or_default()
                };

                // Lazy plan: only recompute when we have no cached steps.
                // The initial plan ignores other workers — they're transient
                // obstacles — but explosions and printers persist for
                // RESPAWN_DELAY_TICKS, so they're worth routing around
                // eagerly.
                if nav.plan.is_empty() {
                    if let Some(prev) = nav.reserved_tile.take() {
                        resource_claims.remove(&prev);
                    }
                    let plan = make_plan(*pos, &resource_claims, &static_blockers);
                    if let (Target::Resource(_), false) = (target, plan.is_empty()) {
                        let dest = path_destination(*pos, &plan);
                        nav.reserved_tile = Some(dest);
                        resource_claims.insert(dest);
                    }
                    nav.plan = plan;
                }
                // Attempt one step. On success, drain the planned direction.
                // On a bump, throw the cached plan out and re-plan against
                // the actual occupancy — and if even that fails, sidestep.
                if let Some(&dir) = nav.plan.front() {
                    if step_in_direction(
                        &world,
                        &mut pos,
                        &mut facing,
                        dir,
                        &mut occupied,
                    ) {
                        nav.plan.pop_front();
                        moved = true;
                    } else {
                        blocked = true;
                        nav.plan.clear();
                        if let Some(prev) = nav.reserved_tile.take() {
                            resource_claims.remove(&prev);
                        }
                        // Re-plan with every other worker treated as a wall.
                        // We exclude ourselves so we can leave our own tile.
                        let mut obstacles = occupied.clone();
                        obstacles.remove(&*pos);
                        let alt = make_plan(*pos, &resource_claims, &obstacles);
                        if !alt.is_empty() {
                            if matches!(target, Target::Resource(_)) {
                                let dest = path_destination(*pos, &alt);
                                nav.reserved_tile = Some(dest);
                                resource_claims.insert(dest);
                            }
                            nav.plan = alt;
                            // We don't take the first step inline — wait a
                            // tick. Next tick the plan executes from the
                            // current position.
                        } else {
                            // No detour exists (corridor, dead end, etc.).
                            // Sidestep into any open neighbor other than the
                            // bumped direction so the standoff breaks. We
                            // iterate CARDINAL_DIRS in its fixed [N, S, E, W]
                            // order, skipping the bumped direction — the
                            // first cardinal that's free wins.
                            for sidestep in CARDINAL_DIRS {
                                if sidestep == dir {
                                    continue;
                                }
                                if step_in_direction(
                                    &world,
                                    &mut pos,
                                    &mut facing,
                                    sidestep,
                                    &mut occupied,
                                ) {
                                    moved = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Advance pc when there's genuinely nothing left to do — the
                // plan drained via successful steps, or no path could ever be
                // found. A bump leaves us still trying to navigate.
                advance_pc = !blocked && nav.plan.is_empty();
            }
        }
        if advance_pc {
            prog.pc = (prog.pc + 1) % prog.instructions.len();
        }

        // Update the bump counter. Any movement (planned or sidestep) resets
        // it — productive workers never die. A blocked intent without
        // movement increments it; at MAX_BUMPS the worker spills its
        // inventory and despawns.
        if let Some(bumps) = bumps.as_mut() {
            if moved {
                bumps.0 = 0;
            } else if blocked {
                bumps.0 += 1;
                if bumps.0 >= MAX_BUMPS {
                    occupied.remove(&*pos);
                    despawn_with_spill(
                        &mut commands,
                        entity,
                        *pos,
                        &mut inv,
                        &mut nav,
                        &assets,
                        &explosion_assets,
                        &mut resource_claims,
                        &mut build_queue,
                        tick.0,
                    );
                }
            }
        }
    }
}

// Walks a plan from `start` and returns the cell it terminates at. Used to
// derive the destination of a BFS path so it can be reserved without changing
// find_path's signature.
// Centralizes the death sequence: release any reservation, drop carried
// resources back onto the tile, despawn the worker, spawn an Explosion that
// blocks the death tile + renders for RESPAWN_DELAY_TICKS, and add one to
// the BuildQueue so advance_build_queue eventually spawns a replacement.
// Shared by the MAX_BUMPS-stuck path and the per-tick explosion roll.
#[allow(clippy::too_many_arguments)]
fn despawn_with_spill(
    commands: &mut Commands,
    entity: Entity,
    pos: GridPos,
    inv: &mut Inventory,
    nav: &mut NavState,
    assets: &ResourceAssets,
    explosion_assets: &ExplosionAssets,
    resource_claims: &mut HashSet<GridPos>,
    build_queue: &mut BuildQueue,
    current_tick: u64,
) {
    if let Some(prev) = nav.reserved_tile.take() {
        resource_claims.remove(&prev);
    }
    while let Some(kind) = inv.queue.pop_front() {
        spawn_resource_node(commands, assets, kind, pos);
    }
    commands.entity(entity).despawn();
    let (ex, ez) = grid_to_world(pos.x, pos.y);
    commands.spawn((
        Explosion {
            clear_at: current_tick + RESPAWN_DELAY_TICKS,
        },
        pos,
        Mesh3d(explosion_assets.mesh.clone()),
        MeshMaterial3d(explosion_assets.material.clone()),
        Transform::from_xyz(ex, 0.5, ez),
    ));
    build_queue.pending += 1;
}

// First passable BUILD_PAD_OFFSETS cell — that's where the (one) active
// Printer lives. Falls back to START if every offset is impassable (very
// rare given ensure_connected guarantees connectivity).
fn build_pad(world: &World) -> GridPos {
    for (dx, dy) in BUILD_PAD_OFFSETS {
        let pad = GridPos {
            x: START.x + dx,
            y: START.y + dy,
        };
        if matches!(world.get(pad.x, pad.y), Some(t) if t.passable()) {
            return pad;
        }
    }
    START
}

// Deterministic per-worker per-tick explosion roll. Returns true with
// approximately `chance_percent` probability — varies by tick AND entity
// index so different workers don't all explode together. Tests pass 0 to
// disable. Workers within EXPLOSION_GRACE_TICKS of `spawned_at` are immune
// regardless of the roll.
fn should_explode(
    current_tick: u64,
    entity_index: u32,
    chance_percent: u32,
    spawned_at: u64,
) -> bool {
    if current_tick.saturating_sub(spawned_at) < EXPLOSION_GRACE_TICKS {
        return false;
    }
    chance_percent > 0
        && tile_hash(current_tick as i32, entity_index as i32) % 100 < chance_percent
}

fn path_destination(start: GridPos, plan: &VecDeque<Direction>) -> GridPos {
    let mut p = start;
    for d in plan {
        let (dx, dy) = d.delta();
        p.x += dx;
        p.y += dy;
    }
    p
}

fn orbit_camera_input(
    mut contexts: EguiContexts,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut q: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    let blocked_by_ui = contexts
        .ctx_mut()
        .map(|c| c.is_pointer_over_area() || c.wants_pointer_input())
        .unwrap_or(false);

    let mut delta = Vec2::ZERO;
    for ev in motion.read() {
        delta += ev.delta;
    }
    let mut scroll = 0.0_f32;
    for ev in wheel.read() {
        scroll += match ev.unit {
            MouseScrollUnit::Line => ev.y,
            MouseScrollUnit::Pixel => ev.y * 0.05,
        };
    }

    if blocked_by_ui {
        return;
    }

    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    let rmb = buttons.pressed(MouseButton::Right);
    let mmb = buttons.pressed(MouseButton::Middle);

    for (mut orbit, mut tf) in &mut q {
        let mut changed = false;

        if delta != Vec2::ZERO {
            let panning = mmb || (rmb && shift);
            let orbiting = rmb && !shift;

            if panning {
                let right = Vec3::from(tf.right());
                let up = Vec3::from(tf.up());
                let scale = orbit.distance * 0.0015;
                orbit.focus += -right * delta.x * scale + up * delta.y * scale;
                changed = true;
            } else if orbiting {
                orbit.yaw -= delta.x * 0.005;
                // clamp pitch to avoid flipping or going underground
                orbit.pitch = (orbit.pitch - delta.y * 0.005).clamp(0.1, 1.5);
                changed = true;
            }
        }

        if scroll != 0.0 {
            orbit.distance = (orbit.distance * (1.0 - scroll * 0.1)).clamp(3.0, 80.0);
            changed = true;
        }

        if changed {
            *tf = orbit.transform();
        }
    }
}

// Mirror each worker's Inventory.queue onto its CarrySlot children: visible
// + colored when occupied, hidden when empty. Runs every frame so a drop or
// pickup is reflected on the next render with no extra wiring.
fn update_carry_display(
    workers: Query<(&Inventory, &Children), With<Worker>>,
    mut slots: Query<(
        &CarrySlot,
        &mut Visibility,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
    assets: Res<ResourceAssets>,
) {
    for (inv, children) in &workers {
        for &child in children {
            let Ok((slot, mut vis, mut mat)) = slots.get_mut(child) else {
                continue;
            };
            match inv.queue.get(slot.0) {
                Some(&kind) => {
                    *vis = Visibility::Visible;
                    mat.0 = assets.material_for(kind);
                }
                None => *vis = Visibility::Hidden,
            }
        }
    }
}

// Visual flourish — slow Y rotation so energy gems catch the eye. Grass and
// wood don't spin; they're meant to read as static groundcover.
fn spin_energy(time: Res<Time>, mut q: Query<(&ResourceNode, &mut Transform)>) {
    let dt = time.delta_secs();
    for (res, mut tf) in &mut q {
        if matches!(res.kind, ResourceKind::Energy) {
            tf.rotate_y(dt * 1.5);
        }
    }
}

// Animate explosions: scale shrinks from 1.0 → 0.0 across the lifetime,
// using the interpolation fraction inside the current fixed-tick step so
// the visual is buttery-smooth. clear_explosions handles actual despawn.
fn animate_explosions(
    fixed_time: Res<Time<Fixed>>,
    tick: Res<Tick>,
    mut q: Query<(&Explosion, &mut Transform)>,
) {
    let frac = fixed_time.overstep_fraction();
    for (ex, mut tf) in &mut q {
        let ticks_left = ex.clear_at.saturating_sub(tick.0) as f32;
        let remaining = (ticks_left - frac).max(0.0) / RESPAWN_DELAY_TICKS as f32;
        let scale = remaining.clamp(0.0, 1.0);
        tf.scale = Vec3::splat(scale);
        tf.rotate_y(frac * 0.2);
    }
}

// Animate printers: scale grows 0.1 → 1.0 over RESPAWN_DELAY_TICKS, with a
// gentle hover bob so the "building" placeholder reads as alive. Hovers
// above its own GridPos — the tile where the rebuilt worker will appear.
fn animate_printers(
    fixed_time: Res<Time<Fixed>>,
    tick: Res<Tick>,
    time: Res<Time>,
    mut q: Query<(&Printer, &GridPos, &mut Transform)>,
) {
    let frac = fixed_time.overstep_fraction();
    let seconds = time.elapsed_secs();
    for (p, pos, mut tf) in &mut q {
        let (px, pz) = grid_to_world(pos.x, pos.y);
        let ticks_left = p.due_tick.saturating_sub(tick.0) as f32;
        // elapsed includes the current step's fractional progress so the
        // visual finishes growing exactly when respawn_workers fires.
        let elapsed = ((RESPAWN_DELAY_TICKS as f32) - ticks_left + frac)
            .clamp(0.0, RESPAWN_DELAY_TICKS as f32);
        let scale = (0.1 + 0.9 * (elapsed / RESPAWN_DELAY_TICKS as f32)).min(1.0);
        tf.scale = Vec3::splat(scale);
        tf.translation = Vec3::new(px, 1.6 + (seconds * 2.0).sin() * 0.1, pz);
        tf.rotate_y(0.05);
    }
}

// Runs in FixedUpdate BEFORE step_workers. Snapshots the previous-frame state
// of every interpolated component, so step_workers only has to write "current"
// values. Doing this unconditionally is what prevents the visual "pop-back"
// when a tick doesn't change position or facing (e.g. Pickup, Drop, Wait).
fn snapshot_anim_state(
    mut anim_q: Query<&mut MoveAnim>,
    mut facing_q: Query<&mut Facing>,
) {
    for mut a in &mut anim_q {
        a.prev = a.current;
    }
    for mut f in &mut facing_q {
        f.prev_yaw = f.current_yaw;
    }
}

// Runs in FixedUpdate AFTER step_workers. Re-derives anim.current from the
// (possibly updated) GridPos. Runs unconditionally — when GridPos didn't
// change, current ends up equal to prev and interpolation is a no-op.
fn sync_anim_current(mut q: Query<(&GridPos, &mut MoveAnim)>) {
    for (pos, mut anim) in &mut q {
        let (x, z) = grid_to_world(pos.x, pos.y);
        anim.current = Vec3::new(x, anim.current.y, z);
    }
}

// Runs in Update every frame. Interpolates Transform between prev and current
// using the fraction of time elapsed in the current fixed-tick step. The
// visual lags the simulation by up to one tick but is perfectly smooth.
fn interpolate_transforms(
    fixed_time: Res<Time<Fixed>>,
    mut q: Query<(&MoveAnim, Option<&Facing>, &mut Transform)>,
) {
    let t = fixed_time.overstep_fraction();
    for (anim, facing, mut tf) in &mut q {
        tf.translation = anim.prev.lerp(anim.current, t);
        if let Some(f) = facing {
            let yaw = lerp_yaw(f.prev_yaw, f.current_yaw, t);
            tf.rotation = Quat::from_rotation_y(yaw);
        }
    }
}

fn show_resource_counts(ui: &mut egui::Ui, header: &str, counts: &[u32; ResourceKind::COUNT]) {
    ui.label(header);
    for kind in ResourceKind::ALL {
        ui.monospace(format!("  {}: {}", kind.label(), counts[kind as usize]));
    }
}

fn editor_ui(
    mut contexts: EguiContexts,
    mut editor: ResMut<Editor>,
    mut q: Query<(&mut Program, &Inventory, &mut NavState), With<Worker>>,
    bases: Query<&Base>,
    tick: Res<Tick>,
    printers: Query<&Printer>,
    queue: Res<BuildQueue>,
) {
    let Ok(ctx) = contexts.ctx_mut() else { return };
    egui::SidePanel::left("editor")
        .default_width(260.0)
        .show(ctx, |ui| {
            ui.heading("Worker Program");
            ui.label("One instruction per line. Tokens:");
            ui.monospace("N S E W Wait Drop");
            ui.monospace("pickup [energy|grass|wood]");
            ui.monospace("navigate_to(closest, energy|grass|wood|base)");
            ui.label("'#' starts a comment.");
            ui.separator();

            ui.add(
                egui::TextEdit::multiline(&mut editor.source)
                    .desired_rows(16)
                    .desired_width(f32::INFINITY)
                    .font(egui::TextStyle::Monospace),
            );

            if ui.button("Compile & Load").clicked() {
                match parse_program(&editor.source) {
                    Ok(instrs) => {
                        let n = instrs.len();
                        for (mut prog, _, mut nav) in &mut q {
                            prog.instructions = instrs.clone();
                            prog.pc = 0;
                            // Drop any cached plan + reservation so the new
                            // program doesn't continue walking toward a tile
                            // the old script was targeting.
                            *nav = NavState::default();
                        }
                        // Cache the freshly compiled program so respawned
                        // workers also pick up the new script.
                        editor.compiled_program = instrs;
                        editor.status = format!("Loaded {n} instruction(s).");
                    }
                    Err(e) => {
                        editor.status = format!("Error: {e}");
                    }
                }
            }

            ui.separator();
            ui.label(&editor.status);
            ui.separator();
            ui.label(format!("tick: {}", tick.0));
            // All workers run the same script, so pc/program length are the
            // same across them; sample the first. Energy is per-worker so we
            // sum it.
            ui.label(format!("workers: {}", q.iter().count()));
            if let Some((prog, _, _)) = q.iter().next() {
                ui.label(format!(
                    "pc: {} / {}",
                    prog.pc,
                    prog.instructions.len()
                ));
            }
            let active = printers.iter().count();
            let total_pending = active + queue.pending as usize;
            if total_pending > 0 {
                ui.label(format!("building: {total_pending}"));
                // Progress bar for the (at most one) active build.
                for p in &printers {
                    let ticks_left = p.due_tick.saturating_sub(tick.0);
                    let elapsed = RESPAWN_DELAY_TICKS.saturating_sub(ticks_left);
                    let progress = elapsed as f32 / RESPAWN_DELAY_TICKS as f32;
                    ui.add(
                        egui::ProgressBar::new(progress.clamp(0.0, 1.0))
                            .text(format!("{elapsed}/{RESPAWN_DELAY_TICKS}")),
                    );
                }
                if queue.pending > 0 {
                    ui.label(format!("queued: {}", queue.pending));
                }
            }
            // Sum each kind across all worker inventories. Per-worker queue
            // contents aren't shown — that'd need N panels for N workers.
            let mut carried = [0u32; ResourceKind::COUNT];
            for (_, inv, _) in &q {
                for &k in &inv.queue {
                    carried[k as usize] += 1;
                }
            }
            show_resource_counts(ui, "carried (all workers):", &carried);
            if let Ok(base) = bases.single() {
                show_resource_counts(ui, "delivered:", &base.stored);
            }
            ui.separator();
            ui.label("Camera:");
            ui.monospace("RMB drag  — orbit");
            ui.monospace("Shift+RMB — pan");
            ui.monospace("MMB drag  — pan");
            ui.monospace("Scroll    — zoom");
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_grass_world() -> World {
        World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        }
    }

    fn place(world: &mut World, x: i32, y: i32, t: Terrain) {
        world.tiles[World::idx(x, y)] = t;
    }

    // Standalone BFS so connectivity assertions aren't tautological with
    // World::flood_from — if both broke the same way, the test would still pass.
    fn bfs_reachable(world: &World, sx: i32, sy: i32) -> Vec<bool> {
        let mut seen = vec![false; (GRID_W * GRID_H) as usize];
        let mut queue = VecDeque::from([(sx, sy)]);
        while let Some((x, y)) = queue.pop_front() {
            if !(0..GRID_W).contains(&x) || !(0..GRID_H).contains(&y) {
                continue;
            }
            let i = World::idx(x, y);
            if seen[i] || !world.tiles[i].passable() {
                continue;
            }
            seen[i] = true;
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                queue.push_back((x + dx, y + dy));
            }
        }
        seen
    }

    // --- find_path -----------------------------------------------------------

    #[test]
    fn find_path_returns_empty_when_start_is_goal() {
        let w = flat_grass_world();
        let p = find_path(
            &w,
            GridPos { x: 5, y: 5 },
            |p| p == GridPos { x: 5, y: 5 },
            &HashSet::new(),
        );
        assert_eq!(p, Some(VecDeque::new()));
    }

    #[test]
    fn find_path_walks_a_straight_line_on_open_grass() {
        let w = flat_grass_world();
        let p = find_path(
            &w,
            GridPos { x: 5, y: 5 },
            |p| p == GridPos { x: 8, y: 5 },
            &HashSet::new(),
        )
        .unwrap();
        assert_eq!(p, VecDeque::from(vec![Direction::East; 3]));
    }

    #[test]
    fn find_path_detours_around_a_wall() {
        let mut w = flat_grass_world();
        // Single-cell wall directly east of (5,5); detour must go north or south.
        place(&mut w, 6, 5, Terrain::Wall);
        let p = find_path(
            &w,
            GridPos { x: 5, y: 5 },
            |p| p == GridPos { x: 7, y: 5 },
            &HashSet::new(),
        )
        .unwrap();
        // Manhattan distance is 2; the detour adds 2 extra steps.
        assert_eq!(p.len(), 4);
    }

    #[test]
    fn find_path_returns_none_when_target_is_walled_in() {
        let mut w = flat_grass_world();
        for (dx, dy) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
            place(&mut w, 7 + dx, 5 + dy, Terrain::Wall);
        }
        let p = find_path(
            &w,
            GridPos { x: 5, y: 5 },
            |p| p == GridPos { x: 7, y: 5 },
            &HashSet::new(),
        );
        assert_eq!(p, None);
    }

    #[test]
    fn find_path_returns_none_when_no_cell_matches() {
        let w = flat_grass_world();
        let p = find_path(&w, GridPos { x: 5, y: 5 }, |_| false, &HashSet::new());
        assert_eq!(p, None);
    }

    #[test]
    fn find_path_picks_the_closest_of_multiple_targets() {
        let w = flat_grass_world();
        let near = GridPos { x: 5, y: 6 };
        let far = GridPos { x: 5, y: 12 };
        let p = find_path(
            &w,
            GridPos { x: 5, y: 5 },
            |p| p == near || p == far,
            &HashSet::new(),
        )
        .unwrap();
        // BFS expands by distance, so the 1-step target wins over the 7-step one.
        // (+1 in grid Y is South after the N/S swap.)
        assert_eq!(p, VecDeque::from(vec![Direction::South]));
    }

    // --- worker_start_positions ---------------------------------------------

    #[test]
    fn worker_start_positions_returns_start_first() {
        let w = flat_grass_world();
        let starts =
            worker_start_positions(&w, GridPos { x: 5, y: 5 }, 1, &HashSet::new());
        assert_eq!(starts, vec![GridPos { x: 5, y: 5 }]);
    }

    #[test]
    fn worker_start_positions_returns_n_distinct_cells() {
        let w = flat_grass_world();
        let starts =
            worker_start_positions(&w, GridPos { x: 5, y: 5 }, 4, &HashSet::new());
        assert_eq!(starts.len(), 4);
        // All distinct.
        for i in 0..starts.len() {
            for j in (i + 1)..starts.len() {
                assert_ne!(starts[i], starts[j], "duplicate start at {i} and {j}");
            }
        }
        // First slot is always the requested start cell.
        assert_eq!(starts[0], GridPos { x: 5, y: 5 });
    }

    #[test]
    fn worker_start_positions_skips_impassable_neighbors() {
        let mut w = flat_grass_world();
        // East neighbor wall, west neighbor water. North/south stay passable,
        // so 3 cells (start + N + S) must come back — and neither blocked
        // neighbor cell should appear.
        place(&mut w, 6, 5, Terrain::Wall);
        place(&mut w, 4, 5, Terrain::Water);
        let starts =
            worker_start_positions(&w, GridPos { x: 5, y: 5 }, 3, &HashSet::new());
        assert_eq!(starts.len(), 3);
        for p in &starts {
            let t = w.get(p.x, p.y).unwrap();
            assert!(t.passable(), "start {p:?} landed on impassable {t:?}");
            assert_ne!(*p, GridPos { x: 6, y: 5 });
            assert_ne!(*p, GridPos { x: 4, y: 5 });
        }
    }

    #[test]
    fn worker_start_positions_caps_when_not_enough_passable_cells() {
        let mut w = flat_grass_world();
        // Box the start cell in — only START itself is passable.
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            place(&mut w, 5 + dx, 5 + dy, Terrain::Wall);
        }
        let starts =
            worker_start_positions(&w, GridPos { x: 5, y: 5 }, 8, &HashSet::new());
        assert_eq!(starts, vec![GridPos { x: 5, y: 5 }]);
    }

    #[test]
    fn worker_start_positions_skips_excluded_tiles_but_expands_through_them() {
        let mut w = flat_grass_world();
        // Wall off S/E/W of start so the only escape is north. The north
        // neighbor (5,4) is grass but excluded (simulating an energy node
        // sitting on it). Without expanding through excluded cells we'd
        // get only (5,5); with it, (5,3) and beyond stay reachable.
        place(&mut w, 5, 6, Terrain::Wall);
        place(&mut w, 6, 5, Terrain::Wall);
        place(&mut w, 4, 5, Terrain::Wall);
        let mut excluded = HashSet::new();
        excluded.insert(GridPos { x: 5, y: 4 });
        let starts = worker_start_positions(&w, GridPos { x: 5, y: 5 }, 3, &excluded);
        assert_eq!(starts.len(), 3, "starts={starts:?}");
        assert_eq!(starts[0], GridPos { x: 5, y: 5 });
        assert!(
            !starts.contains(&GridPos { x: 5, y: 4 }),
            "excluded tile should not appear in starts"
        );
        // The cell two north of start is only reachable by expanding through
        // the excluded tile.
        assert!(
            starts.contains(&GridPos { x: 5, y: 3 }),
            "expected (5,3) reachable via excluded (5,4); starts={starts:?}"
        );
    }

    // --- try_walk ------------------------------------------------------------

    #[test]
    fn try_walk_moves_into_grass() {
        let w = flat_grass_world();
        assert_eq!(
            try_walk(&w, GridPos { x: 5, y: 5 }, Direction::East),
            Some(GridPos { x: 6, y: 5 })
        );
    }

    #[test]
    fn try_walk_is_blocked_by_walls() {
        let mut w = flat_grass_world();
        place(&mut w, 6, 5, Terrain::Wall);
        assert_eq!(try_walk(&w, GridPos { x: 5, y: 5 }, Direction::East), None);
    }

    #[test]
    fn try_walk_is_blocked_by_water() {
        let mut w = flat_grass_world();
        place(&mut w, 6, 5, Terrain::Water);
        assert_eq!(try_walk(&w, GridPos { x: 5, y: 5 }, Direction::East), None);
    }

    #[test]
    fn try_walk_is_blocked_at_grid_boundary() {
        let w = flat_grass_world();
        assert_eq!(
            try_walk(&w, GridPos { x: GRID_W - 1, y: 5 }, Direction::East),
            None
        );
    }

    // --- snapshot + sync (interpolation pop-back regression) -----------------

    fn run_snapshot_sync_once(world: &mut bevy::ecs::world::World) {
        let mut schedule = Schedule::default();
        schedule.add_systems((snapshot_anim_state, sync_anim_current).chain());
        schedule.run(world);
    }

    #[test]
    fn interpolation_does_not_pop_back_when_grid_pos_unchanged() {
        let mut world = bevy::ecs::world::World::new();
        let (x, z) = grid_to_world(1, 2);
        let initial = Vec3::new(x, 0.45, z);
        // Seed with a stale prev (simulating "worker just finished a move last tick").
        let entity = world
            .spawn((
                GridPos { x: 1, y: 2 },
                MoveAnim {
                    prev: Vec3::new(99.0, 0.45, 99.0),
                    current: initial,
                },
            ))
            .id();

        run_snapshot_sync_once(&mut world);

        let anim = world.get::<MoveAnim>(entity).unwrap();
        // After the snapshot+sync cycle on an unchanged GridPos, prev and current
        // must coincide so the next interpolation lerp is a no-op (no pop-back).
        assert_eq!(anim.prev, initial);
        assert_eq!(anim.current, initial);
    }

    #[test]
    fn interpolation_tracks_motion_across_one_tick() {
        let mut world = bevy::ecs::world::World::new();
        let (x0, z0) = grid_to_world(1, 2);
        let initial = Vec3::new(x0, 0.45, z0);
        let entity = world
            .spawn((
                GridPos { x: 1, y: 2 },
                MoveAnim {
                    prev: initial,
                    current: initial,
                },
            ))
            .id();

        // First tick: nothing has moved — confirm steady-state.
        run_snapshot_sync_once(&mut world);
        let anim = world.get::<MoveAnim>(entity).unwrap();
        assert_eq!(anim.prev, initial);
        assert_eq!(anim.current, initial);

        // Simulate step_workers moving the worker east between snapshot and sync.
        // The schedule runs both systems in one pass, so we mutate GridPos first
        // and let the next cycle observe it.
        world.get_mut::<GridPos>(entity).unwrap().x = 2;
        run_snapshot_sync_once(&mut world);

        let (x1, z1) = grid_to_world(2, 2);
        let anim = world.get::<MoveAnim>(entity).unwrap();
        assert_eq!(anim.prev, initial, "prev must be where we were last tick");
        assert_eq!(
            anim.current,
            Vec3::new(x1, 0.45, z1),
            "current must reflect the new GridPos"
        );
    }

    // --- step_workers reservation + pickup ----------------------------------

    // step_workers reads Res<ResourceAssets> for the eviction respawn path.
    // Tests don't exercise that path (queue stays under capacity) but Bevy
    // still requires the resource to exist, so insert dummy handles.
    fn dummy_resource_assets() -> ResourceAssets {
        ResourceAssets {
            visuals: ResourceKind::ALL.map(|_| ResourceVisual {
                mesh: Handle::default(),
                material: Handle::default(),
                y: 0.0,
                rotation: Quat::IDENTITY,
            }),
        }
    }

    fn count_kind(inv: &Inventory, kind: ResourceKind) -> u32 {
        inv.queue.iter().filter(|&&k| k == kind).count() as u32
    }

    fn dummy_explosion_assets() -> ExplosionAssets {
        ExplosionAssets {
            mesh: Handle::default(),
            material: Handle::default(),
        }
    }

    fn dummy_printer_assets() -> PrinterAssets {
        PrinterAssets {
            mesh: Handle::default(),
            material: Handle::default(),
        }
    }

    // Insert the resources that step_workers needs beyond World + ResourceAssets.
    // Most tests want explosions disabled (chance = 0) so they aren't flaky.
    fn install_step_workers_resources(world: &mut bevy::ecs::world::World) {
        world.insert_resource(Tick::default());
        world.insert_resource(ExplosionChance(0));
        world.insert_resource(BuildQueue::default());
        world.insert_resource(dummy_explosion_assets());
        world.insert_resource(dummy_printer_assets());
    }

    // Spawn a stationary worker that runs Wait forever — useful as an
    // obstacle in occupancy tests.
    fn spawn_blocker(world: &mut bevy::ecs::world::World, pos: GridPos) {
        world.spawn((
            Worker,
            pos,
            Inventory::default(),
            NavState::default(),
            Facing {
                prev_yaw: 0.0,
                current_yaw: 0.0,
            },
            Program {
                instructions: vec![Action::Wait],
                pc: 0,
            },
        ));
    }

    fn spawn_navigator(world: &mut bevy::ecs::world::World, pos: GridPos) -> Entity {
        world
            .spawn((
                Worker,
                pos,
                Inventory::default(),
                NavState::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::NavigateTo(
                        NavQualifier::Closest,
                        Target::Resource(ResourceKind::Energy),
                    )],
                    pc: 0,
                },
            ))
            .id()
    }

    #[test]
    fn navigate_to_energy_reserves_target_so_workers_pick_different_tiles() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());

        // Two energy tiles five and six steps north of the workers — far
        // enough that one-tick paths don't drain to empty, so reserved_tile
        // is still set when we inspect it.
        world.spawn((ResourceNode { kind: ResourceKind::Energy }, GridPos { x: 5, y: 10 }));
        world.spawn((ResourceNode { kind: ResourceKind::Energy }, GridPos { x: 5, y: 11 }));

        let w1 = spawn_navigator(&mut world, GridPos { x: 5, y: 5 });
        let w2 = spawn_navigator(&mut world, GridPos { x: 5, y: 5 });

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        let t1 = world.get::<NavState>(w1).unwrap().reserved_tile;
        let t2 = world.get::<NavState>(w2).unwrap().reserved_tile;
        assert!(t1.is_some() && t2.is_some(), "both workers should hold a claim");
        assert_ne!(t1, t2, "workers must reserve different energy tiles");
        let mut targets = [t1.unwrap(), t2.unwrap()];
        targets.sort_by_key(|p| (p.y, p.x));
        assert_eq!(
            targets,
            [GridPos { x: 5, y: 10 }, GridPos { x: 5, y: 11 }]
        );
    }

    #[test]
    fn pickup_does_not_unclaim_tile_within_same_tick() {
        // Two workers, two energy tiles. Worker A is already on its
        // reserved tile and Pickups this tick. Worker B is far away and
        // plans navigate_to(energy) this tick. Because A's despawn is
        // deferred, resource_q still lists A's tile during B's planning —
        // so the reservation set must keep A's tile claimed until next
        // tick, otherwise B would re-target the stale tile.
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());
        let a_tile = GridPos { x: 5, y: 5 };
        let other = GridPos { x: 10, y: 10 };
        world.spawn((ResourceNode { kind: ResourceKind::Energy }, a_tile));
        world.spawn((ResourceNode { kind: ResourceKind::Energy }, other));

        // Worker A — about to pick up at its reserved tile.
        world.spawn((
            Worker,
            a_tile,
            Inventory::default(),
            NavState {
                plan: VecDeque::new(),
                reserved_tile: Some(a_tile),
            },
            Facing {
                prev_yaw: 0.0,
                current_yaw: 0.0,
            },
            Program {
                instructions: vec![Action::Pickup(None)],
                pc: 0,
            },
        ));
        // Worker B — about to plan a fresh navigate_to(energy).
        let b = world
            .spawn((
                Worker,
                GridPos { x: 0, y: 0 },
                Inventory::default(),
                NavState::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::NavigateTo(
                        NavQualifier::Closest,
                        Target::Resource(ResourceKind::Energy),
                    )],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        let target_b = world.get::<NavState>(b).unwrap().reserved_tile;
        assert_ne!(
            target_b,
            Some(a_tile),
            "B targeted the tile A just picked up — claim was released too eagerly"
        );
        assert_eq!(
            target_b,
            Some(other),
            "B should have targeted the only other available tile"
        );
    }

    #[test]
    fn pickup_releases_reservation() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());
        world.spawn((ResourceNode { kind: ResourceKind::Energy }, GridPos { x: 5, y: 5 }));

        // Worker is standing on an energy tile with a stale reservation,
        // running Pickup. After the tick, the reservation must be cleared
        // so other workers' next plan sees the tile as free.
        let w = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState {
                    plan: VecDeque::new(),
                    reserved_tile: Some(GridPos { x: 5, y: 5 }),
                },
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Pickup(None)],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(
            world.get::<NavState>(w).unwrap().reserved_tile,
            None,
            "Pickup must release the reservation"
        );
        assert_eq!(
            count_kind(world.get::<Inventory>(w).unwrap(), ResourceKind::Energy),
            1,
        );
    }

    // --- step_in_direction occupancy ----------------------------------------

    #[test]
    fn step_in_direction_blocked_by_occupied_destination() {
        let w = flat_grass_world();
        let mut pos = GridPos { x: 5, y: 5 };
        let mut facing = Facing {
            prev_yaw: 0.0,
            current_yaw: 0.0,
        };
        let mut occupied: HashSet<GridPos> =
            [pos, GridPos { x: 5, y: 4 }].into_iter().collect();

        let moved =
            step_in_direction(&w, &mut pos, &mut facing, Direction::North, &mut occupied);

        // Position unchanged, but facing still updates so the worker visibly
        // turns toward the blocker (mirrors the wall-block behavior).
        assert!(!moved, "blocked step should report no movement");
        assert_eq!(pos, GridPos { x: 5, y: 5 });
        assert_eq!(facing.current_yaw, Direction::North.yaw());
        assert!(occupied.contains(&GridPos { x: 5, y: 5 }));
        assert!(occupied.contains(&GridPos { x: 5, y: 4 }));
    }

    #[test]
    fn step_in_direction_moves_into_free_tile_and_updates_set() {
        let w = flat_grass_world();
        let mut pos = GridPos { x: 5, y: 5 };
        let mut facing = Facing {
            prev_yaw: 0.0,
            current_yaw: 0.0,
        };
        let mut occupied: HashSet<GridPos> = [pos].into_iter().collect();

        let moved =
            step_in_direction(&w, &mut pos, &mut facing, Direction::North, &mut occupied);

        assert!(moved, "successful step should report movement");
        assert_eq!(pos, GridPos { x: 5, y: 4 });
        assert!(!occupied.contains(&GridPos { x: 5, y: 5 }), "old tile freed");
        assert!(occupied.contains(&GridPos { x: 5, y: 4 }), "new tile claimed");
    }

    #[test]
    fn bump_during_navigate_to_replans_around_blocker() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());
        // Energy at (5,3): direct path from A is straight north, but B
        // parks at (5,4) blocking that path. After one tick A should still
        // be at (5,5) (we don't take an inline step), still on navigate_to,
        // and the cached plan should now detour around B (no longer start
        // with North).
        world.spawn((
            ResourceNode {
                kind: ResourceKind::Energy,
            },
            GridPos { x: 5, y: 3 },
        ));
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState {
                    plan: VecDeque::from(vec![Direction::North, Direction::North]),
                    reserved_tile: None,
                },
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::NavigateTo(
                        NavQualifier::Closest,
                        Target::Resource(ResourceKind::Energy),
                    )],
                    pc: 0,
                },
            ))
            .id();
        spawn_blocker(&mut world, GridPos { x: 5, y: 4 });

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(*world.get::<GridPos>(a).unwrap(), GridPos { x: 5, y: 5 });
        let plan = &world.get::<NavState>(a).unwrap().plan;
        assert!(
            !plan.is_empty(),
            "expected a fresh detour plan, got empty; should re-plan around B"
        );
        assert_ne!(
            plan[0],
            Direction::North,
            "re-plan must route around the blocker, not back through them; plan={plan:?}"
        );
        assert_eq!(
            world.get::<Program>(a).unwrap().pc,
            0,
            "pc should not advance off navigate_to while we haven't arrived"
        );
    }

    #[test]
    fn bump_with_no_alt_path_sidesteps_into_open_neighbor() {
        // Tight corridor: only path from (5,5) to energy at (5,3) is
        // through (5,4) — boxed in by walls on the other sides of both
        // start and target. (4,5) is left as grass to provide a single
        // valid sidestep.
        let mut tiles = vec![Terrain::Grass; (GRID_W * GRID_H) as usize];
        for (wx, wy) in [
            (4, 4),
            (6, 4),
            (4, 3),
            (6, 3),
            (5, 2),
            (6, 5),
            (5, 6),
        ] {
            tiles[World::idx(wx, wy)] = Terrain::Wall;
        }
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World { tiles });
        world.insert_resource(dummy_resource_assets());
        world.spawn((
            ResourceNode {
                kind: ResourceKind::Energy,
            },
            GridPos { x: 5, y: 3 },
        ));

        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::NavigateTo(
                        NavQualifier::Closest,
                        Target::Resource(ResourceKind::Energy),
                    )],
                    pc: 0,
                },
            ))
            .id();
        spawn_blocker(&mut world, GridPos { x: 5, y: 4 });

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        // Initial plan goes N, A bumps B, re-plan with B as obstacle finds
        // no alternative (all other neighbors of (5,5) are walls). Sidestep
        // iterates CARDINAL_DIRS skipping N; S/E are walls, W=(4,5) is
        // grass and free.
        assert_eq!(
            *world.get::<GridPos>(a).unwrap(),
            GridPos { x: 4, y: 5 },
            "A should sidestep west — the only open non-bumped neighbor"
        );
        assert_eq!(
            world.get::<Program>(a).unwrap().pc,
            0,
            "still on navigate_to; re-plan happens next tick from new pos"
        );
    }

    #[test]
    fn workers_cannot_step_onto_another_worker() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());
        // A is at (5,5) and wants to walk North. B is parked at (5,4) running
        // Wait — so A's destination is permanently occupied this tick.
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Move(Direction::North)],
                    pc: 0,
                },
            ))
            .id();
        spawn_blocker(&mut world, GridPos { x: 5, y: 4 });

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(
            *world.get::<GridPos>(a).unwrap(),
            GridPos { x: 5, y: 5 },
            "A should bump off B and stay put"
        );
    }

    // --- bump count + despawn ----------------------------------------------

    #[test]
    fn bump_count_increments_when_move_is_blocked() {
        let mut w = flat_grass_world();
        place(&mut w, 5, 4, Terrain::Wall);
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(w);
        world.insert_resource(dummy_resource_assets());

        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                BumpCount::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Move(Direction::North)],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(world.get::<BumpCount>(a).unwrap().0, 1);
        assert_eq!(*world.get::<GridPos>(a).unwrap(), GridPos { x: 5, y: 5 });
    }

    #[test]
    fn bump_count_resets_on_successful_move() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                BumpCount(7),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Move(Direction::East)],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(
            world.get::<BumpCount>(a).unwrap().0,
            0,
            "successful step must reset the bump counter"
        );
        assert_eq!(*world.get::<GridPos>(a).unwrap(), GridPos { x: 6, y: 5 });
    }

    // Build a world where the worker at (5,5) bumps a wall every tick, seed
    // it one tick from MAX_BUMPS so the next tick triggers the despawn-spill,
    // run step_workers once, and report what's left at (5,5).
    fn run_despawn_with_inventory(carried: usize) -> (bool, usize) {
        let mut w = flat_grass_world();
        place(&mut w, 5, 4, Terrain::Wall);
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(w);
        world.insert_resource(dummy_resource_assets());

        let queue: VecDeque<ResourceKind> =
            std::iter::repeat_n(ResourceKind::Energy, carried).collect();
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory { queue },
                NavState::default(),
                BumpCount(MAX_BUMPS - 1),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Move(Direction::North)],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        let despawned = world.get_entity(a).is_err();
        let spilled = world
            .query::<(&ResourceNode, &GridPos)>()
            .iter(&world)
            .filter(|(_, p)| **p == GridPos { x: 5, y: 5 })
            .count();
        (despawned, spilled)
    }

    #[test]
    fn worker_despawns_and_spills_inventory_at_max_bumps() {
        // Inventory::CAPACITY = 2, so the worker can carry at most 2 items.
        let (despawned, spilled) = run_despawn_with_inventory(Inventory::CAPACITY);
        assert!(despawned, "worker should despawn at MAX_BUMPS");
        assert_eq!(
            spilled,
            Inventory::CAPACITY,
            "expected one ResourceNode per carried item"
        );
    }

    #[test]
    fn empty_inventory_despawn_spills_nothing() {
        let (despawned, spilled) = run_despawn_with_inventory(0);
        assert!(despawned);
        assert_eq!(spilled, 0);
    }

    // --- step_workers pickup contention -------------------------------------

    #[test]
    fn pickup_only_one_worker_consumes_same_tile_energy() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());

        let energy_ent = world
            .spawn((ResourceNode { kind: ResourceKind::Energy }, GridPos { x: 5, y: 5 }))
            .id();

        let pickup_prog = || Program {
            instructions: vec![Action::Pickup(None)],
            pc: 0,
        };
        let make_worker = |w: &mut bevy::ecs::world::World| {
            w.spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                pickup_prog(),
            ))
            .id()
        };
        let w1 = make_worker(&mut world);
        let w2 = make_worker(&mut world);

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        // Energy entity must be despawned exactly once.
        assert!(
            world.get_entity(energy_ent).is_err(),
            "energy entity should be despawned"
        );
        // Exactly one worker should have picked it up — phantom energy is a bug.
        let e1 = count_kind(world.get::<Inventory>(w1).unwrap(), ResourceKind::Energy);
        let e2 = count_kind(world.get::<Inventory>(w2).unwrap(), ResourceKind::Energy);
        assert_eq!(
            e1 + e2,
            1,
            "expected exactly one worker to grab the energy, got e1={e1} e2={e2}"
        );
    }

    #[test]
    fn snapshot_pins_facing_prev_to_current() {
        let mut world = bevy::ecs::world::World::new();
        // Seed with a stale prev_yaw, as would happen one tick after a Move.
        let entity = world
            .spawn(Facing {
                prev_yaw: 0.0,
                current_yaw: 1.5,
            })
            .id();

        let mut schedule = Schedule::default();
        schedule.add_systems(snapshot_anim_state);
        schedule.run(&mut world);

        let f = world.get::<Facing>(entity).unwrap();
        // Snapshot must collapse prev onto current so interpolation is a no-op
        // until step_workers writes a new current_yaw.
        assert_eq!(f.prev_yaw, 1.5);
        assert_eq!(f.current_yaw, 1.5);
    }

    // --- world generation ----------------------------------------------------

    #[test]
    fn start_cell_is_passable() {
        let world = World::generate();
        assert!(world.get(START.x, START.y).unwrap().passable());
    }

    #[test]
    fn all_passable_cells_reachable_from_start() {
        let world = World::generate();
        let seen = bfs_reachable(&world, START.x, START.y);
        for y in 0..GRID_H {
            for x in 0..GRID_W {
                let t = world.get(x, y).unwrap();
                if t.passable() {
                    assert!(
                        seen[World::idx(x, y)],
                        "passable cell ({x}, {y}) = {t:?} is unreachable from START"
                    );
                }
            }
        }
    }

    #[test]
    fn ensure_connected_links_isolated_islands() {
        // Wall everywhere except two lone grass cells in opposite corners.
        let mut tiles = vec![Terrain::Wall; (GRID_W * GRID_H) as usize];
        tiles[World::idx(START.x, START.y)] = Terrain::Grass;
        let far = (GRID_W - 1, GRID_H - 1);
        tiles[World::idx(far.0, far.1)] = Terrain::Grass;

        let mut world = World { tiles };
        world.ensure_connected();

        let seen = bfs_reachable(&world, START.x, START.y);
        assert!(
            seen[World::idx(far.0, far.1)],
            "far corner should be reachable after ensure_connected"
        );
    }

    // --- parser --------------------------------------------------------------

    #[test]
    fn parse_program_recognizes_navigate_to_each_resource_kind() {
        let src = "\
navigate_to(closest, energy)
navigate_to(closest, grass)
navigate_to(closest, wood)
navigate_to(closest, base)
";
        let actions = parse_program(src).unwrap();
        assert_eq!(
            actions,
            vec![
                Action::NavigateTo(NavQualifier::Closest, Target::Resource(ResourceKind::Energy)),
                Action::NavigateTo(NavQualifier::Closest, Target::Resource(ResourceKind::Grass)),
                Action::NavigateTo(NavQualifier::Closest, Target::Resource(ResourceKind::Wood)),
                Action::NavigateTo(NavQualifier::Closest, Target::Base),
            ]
        );
    }

    #[test]
    fn parse_program_pickup_without_kind_is_any() {
        let actions = parse_program("pickup\n").unwrap();
        assert_eq!(actions, vec![Action::Pickup(None)]);
    }

    #[test]
    fn parse_program_pickup_with_kind_filters() {
        let actions = parse_program(
            "pickup(energy)\npickup(grass)\npickup(wood)\n",
        )
        .unwrap();
        assert_eq!(
            actions,
            vec![
                Action::Pickup(Some(ResourceKind::Energy)),
                Action::Pickup(Some(ResourceKind::Grass)),
                Action::Pickup(Some(ResourceKind::Wood)),
            ]
        );
    }

    #[test]
    fn parse_program_rejects_unknown_pickup_kind() {
        let err = parse_program("pickup(stone)").unwrap_err();
        assert!(err.contains("stone"), "error should mention the bad token: {err}");
    }

    #[test]
    fn parse_program_rejects_unknown_resource_target() {
        let err = parse_program("navigate_to(closest, stone)").unwrap_err();
        assert!(
            err.contains("stone"),
            "error should mention the unknown token: {err}"
        );
    }

    // --- inventory queue ----------------------------------------------------

    #[test]
    fn inventory_starts_empty() {
        let inv = Inventory::default();
        assert!(inv.is_empty());
    }

    #[test]
    fn inventory_push_holds_up_to_capacity() {
        let mut inv = Inventory::default();
        inv.push(ResourceKind::Energy);
        inv.push(ResourceKind::Grass);
        assert_eq!(
            inv.queue.iter().copied().collect::<Vec<_>>(),
            vec![ResourceKind::Energy, ResourceKind::Grass]
        );
    }

    #[test]
    fn inventory_push_evicts_oldest_when_full() {
        let mut inv = Inventory::default();
        inv.push(ResourceKind::Energy);
        inv.push(ResourceKind::Grass);
        inv.push(ResourceKind::Wood);
        // Energy (oldest) was evicted; queue now [Grass, Wood].
        assert_eq!(
            inv.queue.iter().copied().collect::<Vec<_>>(),
            vec![ResourceKind::Grass, ResourceKind::Wood]
        );
    }

    #[test]
    fn inventory_push_returns_none_within_capacity() {
        let mut inv = Inventory::default();
        assert_eq!(inv.push(ResourceKind::Energy), None);
        assert_eq!(inv.push(ResourceKind::Grass), None);
    }

    #[test]
    fn inventory_push_returns_evicted_kind_when_full() {
        let mut inv = Inventory::default();
        inv.push(ResourceKind::Energy);
        inv.push(ResourceKind::Grass);
        assert_eq!(inv.push(ResourceKind::Wood), Some(ResourceKind::Energy));
    }

    #[test]
    fn inventory_drain_into_clears_queue_and_increments_counts() {
        let mut inv = Inventory::default();
        inv.push(ResourceKind::Energy);
        inv.push(ResourceKind::Grass);
        let mut counts = [0u32; ResourceKind::COUNT];
        inv.drain_into(&mut counts);
        assert!(inv.is_empty());
        assert_eq!(counts[ResourceKind::Energy as usize], 1);
        assert_eq!(counts[ResourceKind::Grass as usize], 1);
        assert_eq!(counts[ResourceKind::Wood as usize], 0);
    }

    #[test]
    fn value_noise_stays_in_unit_interval() {
        for y in -3..GRID_H + 3 {
            for x in -3..GRID_W + 3 {
                let n = value_noise(x, y);
                assert!((0.0..=1.0).contains(&n), "value_noise({x},{y}) = {n}");
            }
        }
    }

    // --- explosion + respawn -------------------------------------------------

    #[test]
    fn should_explode_returns_false_when_chance_is_zero() {
        // Sample a range — none should ever fire (chance=0, grace passed).
        for tick in EXPLOSION_GRACE_TICKS..(EXPLOSION_GRACE_TICKS + 1000) {
            for ent in 0..10u32 {
                assert!(
                    !should_explode(tick, ent, 0, 0),
                    "tick={tick} ent={ent}"
                );
            }
        }
    }

    #[test]
    fn should_explode_returns_true_when_chance_is_100() {
        // Start past the grace window with spawned_at = 0.
        for tick in EXPLOSION_GRACE_TICKS..(EXPLOSION_GRACE_TICKS + 50) {
            for ent in 0..5u32 {
                assert!(should_explode(tick, ent, 100, 0));
            }
        }
    }

    #[test]
    fn should_explode_is_blocked_by_grace_period() {
        // Even at chance=100, within EXPLOSION_GRACE_TICKS of spawn the
        // worker must not explode.
        for tick in 0..EXPLOSION_GRACE_TICKS {
            assert!(
                !should_explode(tick, 0, 100, 0),
                "tick {tick} should be in grace window"
            );
        }
        // First tick past the grace window: explosion is allowed.
        assert!(should_explode(EXPLOSION_GRACE_TICKS, 0, 100, 0));
    }

    #[test]
    fn should_explode_is_deterministic_per_tick_and_entity() {
        // Same inputs → same output, every time. Use spawned_at = 0 and
        // ticks past the grace window so chance==1 still fires sometimes.
        for tick in [11u64, 100, 9999].iter().copied() {
            for ent in [0, 1, 2, 17, 42].iter().copied() {
                let a = should_explode(tick, ent, 1, 0);
                let b = should_explode(tick, ent, 1, 0);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn should_explode_rate_is_roughly_one_percent() {
        // Sample 10k rolls past the grace window and verify the rate is
        // within reasonable bounds of 1%. Deterministic hash so the bound
        // can be tight without flake.
        let mut hits = 0u32;
        let trials = 10_000u32;
        let start = EXPLOSION_GRACE_TICKS;
        for tick in start..(start + 100) {
            for ent in 0..100u32 {
                if should_explode(tick, ent, 1, 0) {
                    hits += 1;
                }
            }
        }
        // Expect ~100. Allow [60, 160] as wiggle room for hash distribution.
        assert!(
            (60..=160).contains(&hits),
            "expected ~1% of {trials} rolls, got {hits}"
        );
    }

    #[test]
    fn max_bumps_despawn_enqueues_respawn_after_delay() {
        let mut w = flat_grass_world();
        place(&mut w, 5, 4, Terrain::Wall);
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(w);
        world.insert_resource(dummy_resource_assets());

        world.spawn((
            Worker,
            GridPos { x: 5, y: 5 },
            Inventory::default(),
            NavState::default(),
            BumpCount(MAX_BUMPS - 1),
            Facing {
                prev_yaw: 0.0,
                current_yaw: 0.0,
            },
            Program {
                instructions: vec![Action::Move(Direction::North)],
                pc: 0,
            },
        ));

        // Seed tick at a known value so the due tick is predictable.
        world.insert_resource(Tick(50));
        world.insert_resource(ExplosionChance(0));
        world.insert_resource(BuildQueue::default());
        world.insert_resource(dummy_explosion_assets());
        world.insert_resource(dummy_printer_assets());
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        // The death should enqueue a single build (no Printer spawned yet —
        // advance_build_queue handles that next tick).
        assert_eq!(world.resource::<BuildQueue>().pending, 1);
    }

    #[test]
    fn explosion_despawns_and_queues_respawn() {
        // ExplosionChance(100) forces a death on the very first tick.
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());

        let queue: VecDeque<ResourceKind> = std::iter::repeat_n(ResourceKind::Energy, 1).collect();
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory { queue },
                NavState::default(),
                BumpCount::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Wait],
                    pc: 0,
                },
            ))
            .id();

        // Past the explosion grace window so the roll fires (test worker
        // doesn't carry SpawnedAt, so the helper treats it as spawned at 0).
        world.insert_resource(Tick(EXPLOSION_GRACE_TICKS + 7));
        world.insert_resource(ExplosionChance(100));
        world.insert_resource(BuildQueue::default());
        world.insert_resource(dummy_explosion_assets());
        world.insert_resource(dummy_printer_assets());
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert!(world.get_entity(a).is_err(), "explosion should despawn");
        let spilled = world
            .query::<(&ResourceNode, &GridPos)>()
            .iter(&world)
            .filter(|(_, p)| **p == GridPos { x: 5, y: 5 })
            .count();
        assert_eq!(spilled, 1, "carried item should spill onto tile");
        assert_eq!(
            world.resource::<BuildQueue>().pending,
            1,
            "explosion should enqueue a build"
        );
        // Explosion sits at the death tile; no Printer yet (advance_build_queue
        // is a separate system).
        let explosion_tiles: Vec<GridPos> = world
            .query::<(&Explosion, &GridPos)>()
            .iter(&world)
            .map(|(_, p)| *p)
            .collect();
        assert_eq!(explosion_tiles, vec![GridPos { x: 5, y: 5 }]);
        // No Printer exists yet — that's a job for advance_build_queue.
        assert_eq!(world.query::<&Printer>().iter(&world).count(), 0);
    }

    #[test]
    fn explosion_blocks_a_worker_from_stepping_in() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(dummy_resource_assets());

        // Pre-seed an Explosion sitting at A's target tile.
        world.spawn((
            Explosion {
                clear_at: 100, // far in the future, not relevant for this tick
            },
            GridPos { x: 5, y: 4 },
        ));
        let a = world
            .spawn((
                Worker,
                GridPos { x: 5, y: 5 },
                Inventory::default(),
                NavState::default(),
                BumpCount::default(),
                Facing {
                    prev_yaw: 0.0,
                    current_yaw: 0.0,
                },
                Program {
                    instructions: vec![Action::Move(Direction::North)],
                    pc: 0,
                },
            ))
            .id();

        install_step_workers_resources(&mut world);
        let mut schedule = Schedule::default();
        schedule.add_systems(step_workers);
        schedule.run(&mut world);

        assert_eq!(
            *world.get::<GridPos>(a).unwrap(),
            GridPos { x: 5, y: 5 },
            "worker should be blocked by the explosion tile"
        );
    }

    #[test]
    fn clear_explosions_despawns_expired_entities() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(Tick(42));
        let stale = world
            .spawn((
                Explosion { clear_at: 42 }, // exactly due
                GridPos { x: 1, y: 1 },
            ))
            .id();
        let fresh = world
            .spawn((
                Explosion { clear_at: 50 }, // still active
                GridPos { x: 2, y: 2 },
            ))
            .id();

        let mut schedule = Schedule::default();
        schedule.add_systems(clear_explosions);
        schedule.run(&mut world);

        assert!(
            world.get_entity(stale).is_err(),
            "expired explosion should be despawned"
        );
        assert!(
            world.get_entity(fresh).is_ok(),
            "fresh explosion should survive"
        );
    }

    #[test]
    fn advance_build_queue_starts_a_printer_when_slot_is_open() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(Tick(42));
        world.insert_resource(BuildQueue { pending: 3 });
        world.insert_resource(dummy_printer_assets());

        let mut schedule = Schedule::default();
        schedule.add_systems(advance_build_queue);
        schedule.run(&mut world);

        // One Printer should now be active; queue dropped by 1.
        let printers: Vec<&Printer> = world.query::<&Printer>().iter(&world).collect();
        assert_eq!(printers.len(), 1);
        assert_eq!(printers[0].due_tick, 42 + RESPAWN_DELAY_TICKS);
        assert_eq!(world.resource::<BuildQueue>().pending, 2);
    }

    #[test]
    fn advance_build_queue_does_not_start_while_one_is_active() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(Tick(10));
        world.insert_resource(BuildQueue { pending: 5 });
        world.insert_resource(dummy_printer_assets());
        // Active printer not yet due.
        world.spawn((
            Printer { due_tick: 20 },
            GridPos { x: 7, y: 5 },
        ));

        let mut schedule = Schedule::default();
        schedule.add_systems(advance_build_queue);
        schedule.run(&mut world);

        // Still only the one printer; queue unchanged.
        assert_eq!(world.query::<&Printer>().iter(&world).count(), 1);
        assert_eq!(world.resource::<BuildQueue>().pending, 5);
    }

    #[test]
    fn respawn_workers_replaces_due_printer_with_worker() {
        let mut world = bevy::ecs::world::World::new();
        world.insert_resource(World {
            tiles: vec![Terrain::Grass; (GRID_W * GRID_H) as usize],
        });
        world.insert_resource(Tick(10));
        world.insert_resource(Editor::default());
        // Use dummy WorkerAssets via Handle::default — no rendering in test.
        world.insert_resource(WorkerAssets {
            body_mesh: Handle::default(),
            body_mat: Handle::default(),
            nose_mesh: Handle::default(),
            nose_mat: Handle::default(),
            slot_mesh: Handle::default(),
            slot_placeholder_mat: Handle::default(),
        });
        let printer = world
            .spawn((Printer { due_tick: 10 }, GridPos { x: 5, y: 7 }))
            .id();

        let mut schedule = Schedule::default();
        schedule.add_systems(respawn_workers);
        schedule.run(&mut world);

        assert!(
            world.get_entity(printer).is_err(),
            "completed printer should despawn"
        );
        let workers: Vec<(&Worker, &GridPos)> =
            world.query::<(&Worker, &GridPos)>().iter(&world).collect();
        assert_eq!(workers.len(), 1, "one worker should spawn from the printer");
        assert_eq!(
            *workers[0].1,
            GridPos { x: 5, y: 7 },
            "worker should spawn at the printer's own cell"
        );
    }
}
