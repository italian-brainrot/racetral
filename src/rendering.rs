use bevy::{
    asset::RenderAssetUsages,
    camera::RenderTarget,
    image::ImageSampler,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use racetral_physics::{BodyId, Shape};
use serde::Deserialize;

use crate::physics::PhysicsWorld;

/// A camera pose in world space, using the same XYZ convention as bodies.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct CameraPose {
    #[serde(default = "default_camera_position")]
    pub position: [f32; 3],
    #[serde(default = "default_camera_target")]
    pub target: [f32; 3],
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            position: default_camera_position(),
            target: default_camera_target(),
        }
    }
}

fn default_camera_position() -> [f32; 3] {
    [8.0, 6.0, 10.0]
}

fn default_camera_target() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

impl CameraPose {
    pub fn transform(self) -> Transform {
        let position = Vec3::from(self.position);
        let target = Vec3::from(self.target);
        let direction = target - position;
        // `looking_at` needs an up vector perpendicular to the view direction.
        // Y is the normal gameplay default, but it is parallel to an exactly
        // vertical view. Use Z for that case so true top-down cameras remain
        // finite instead of producing a singular rotation.
        let up = if direction.x.abs() <= 1.0e-6
            && direction.z.abs() <= 1.0e-6
            && direction.y.abs() > 1.0e-6
        {
            Vec3::Z
        } else {
            Vec3::Y
        };
        Transform::from_translation(position).looking_at(target, up)
    }
}

#[derive(Clone, Copy, Debug, Resource)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub camera: CameraPose,
    /// Render into an image instead of the primary OS window. Headless UI
    /// roots use this camera as their explicit UI target.
    pub headless: bool,
}

/// Handle to the image rendered by the offscreen camera.
#[derive(Resource, Default)]
pub struct OffscreenTarget {
    pub image: Option<Handle<Image>>,
    pub camera: Option<Entity>,
}

/// Rendering-only command to create a visual for a physics body.
#[derive(Message, Debug)]
pub struct SpawnVisual {
    pub body_id: BodyId,
    pub shape: Shape,
    pub color: [f32; 4],
}

/// Rendering-only command to move the offscreen camera.
#[derive(Message, Debug)]
pub struct CameraTransform {
    pub pose: CameraPose,
}

#[derive(Component, Debug)]
pub struct BodyVisual {
    pub body_id: BodyId,
}

/// Shared by all physics body materials. Keeping one texture avoids creating
/// an image for every cube in the benchmark scene.
#[derive(Resource)]
struct GridTexture(Handle<Image>);

pub struct RenderingPlugin {
    pub config: RenderConfig,
}

impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.config)
            .init_resource::<OffscreenTarget>()
            .add_systems(Startup, (setup_grid_texture, setup_offscreen_renderer))
            .add_systems(
                PostUpdate,
                (
                    spawn_visuals,
                    remove_missing_visuals,
                    sync_visual_transforms,
                    sync_camera,
                )
                    .chain(),
            );
    }
}

const GRID_TEXTURE_SIZE: u32 = 128;
const GRID_CELLS: u32 = 8;
const GRID_LINE_WIDTH: u32 = 2;

/// A light grid with dark lines, multiplied by each body's existing color.
/// The light cells keep dark bodies visible while the lines make rotation and
/// translation apparent without requiring an external image asset.
fn grid_texture() -> Image {
    let cell_size = GRID_TEXTURE_SIZE / GRID_CELLS;
    let mut base = vec![0; (GRID_TEXTURE_SIZE * GRID_TEXTURE_SIZE * 4) as usize];

    for y in 0..GRID_TEXTURE_SIZE {
        for x in 0..GRID_TEXTURE_SIZE {
            let on_line = x % cell_size < GRID_LINE_WIDTH || y % cell_size < GRID_LINE_WIDTH;
            let value = if on_line { 35 } else { 220 };
            let offset = ((y * GRID_TEXTURE_SIZE + x) * 4) as usize;
            base[offset..offset + 3].fill(value);
            base[offset + 3] = 255;
        }
    }

    let mut image = Image::new(
        Extent3d {
            width: GRID_TEXTURE_SIZE,
            height: GRID_TEXTURE_SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        base.clone(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );

    // Bevy uploads all mip levels when the descriptor declares them. Box
    // filtering here prevents the grid from shimmering on distant cubes.
    let mut level = base;
    let mut size = GRID_TEXTURE_SIZE;
    let mut mip_level_count = 1;
    while size > 1 {
        level = downsample_rgba(&level, size);
        image
            .data
            .as_mut()
            .expect("grid image has pixel data")
            .extend_from_slice(&level);
        size /= 2;
        mip_level_count += 1;
    }
    image.texture_descriptor.mip_level_count = mip_level_count;
    image.sampler = ImageSampler::linear();
    image
}

fn downsample_rgba(source: &[u8], size: u32) -> Vec<u8> {
    let next_size = size / 2;
    let mut target = vec![0; (next_size * next_size * 4) as usize];

    for y in 0..next_size {
        for x in 0..next_size {
            for channel in 0..4 {
                let mut sum = 0_u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let source_x = x * 2 + dx;
                        let source_y = y * 2 + dy;
                        let offset = ((source_y * size + source_x) * 4 + channel) as usize;
                        sum += source[offset] as u32;
                    }
                }
                let offset = ((y * next_size + x) * 4 + channel) as usize;
                target[offset] = ((sum + 2) / 4) as u8;
            }
        }
    }
    target
}

fn setup_grid_texture(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    commands.insert_resource(GridTexture(images.add(grid_texture())));
}

fn setup_offscreen_renderer(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    config: Res<RenderConfig>,
    mut target: ResMut<OffscreenTarget>,
) {
    let camera = if config.headless {
        let mut image = Image::new_target_texture(
            config.width,
            config.height,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        // The image is rendered in the render world and read back by Bevy's
        // screenshot system; it is not attached to an OS window.
        image.asset_usage = RenderAssetUsages::RENDER_WORLD;
        let image = images.add(image);
        let camera = commands
            .spawn((
                Camera3d::default(),
                RenderTarget::Image(image.clone().into()),
                config.camera.transform(),
            ))
            .id();
        target.image = Some(image);
        camera
    } else {
        // Windowed mode uses the normal primary-window render target. The
        // same camera also provides the default target for the UI roots.
        commands
            .spawn((Camera3d::default(), config.camera.transform()))
            .id()
    };
    target.camera = Some(camera);

    commands.spawn((
        PointLight {
            intensity: 1_500.0,
            range: 100.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 5_000.0,
            ..default()
        },
        Transform::from_xyz(0.0, 10.0, 0.0).looking_at(Vec3::ZERO, Vec3::Z),
    ));
}

fn spawn_visuals(
    mut commands: Commands,
    mut events: MessageReader<SpawnVisual>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    grid: Res<GridTexture>,
    physics: Res<PhysicsWorld>,
) {
    for event in events.read() {
        let Some(body) = physics.get(event.body_id) else {
            continue;
        };
        let mesh = match event.shape {
            Shape::Box { half_extents } => meshes.add(Cuboid::from_size(half_extents * 2.0)),
            Shape::Sphere { radius } => meshes.add(Sphere::new(radius)),
            Shape::Capsule {
                radius,
                half_height,
            } => meshes.add(Capsule3d::new(radius, half_height * 2.0)),
            Shape::Cylinder {
                radius,
                half_height,
            } => meshes.add(Cylinder::new(radius, half_height * 2.0)),
        };
        let color = event.color;
        let material = materials.add(StandardMaterial {
            base_color: Color::srgba(color[0], color[1], color[2], color[3]),
            base_color_texture: Some(grid.0.clone()),
            ..default()
        });
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            BodyVisual {
                body_id: event.body_id,
            },
            Transform::from_translation(body.position).with_rotation(body.rotation),
        ));
    }
}

fn remove_missing_visuals(
    mut commands: Commands,
    physics: Res<PhysicsWorld>,
    query: Query<(Entity, &BodyVisual)>,
) {
    for (entity, visual) in &query {
        if physics.get(visual.body_id).is_none() {
            commands.entity(entity).despawn();
        }
    }
}

fn sync_visual_transforms(
    physics: Res<PhysicsWorld>,
    mut query: Query<(&BodyVisual, &mut Transform)>,
) {
    for (visual, mut transform) in &mut query {
        if let Some(body) = physics.get(visual.body_id) {
            transform.translation = body.position;
            transform.rotation = body.rotation;
        }
    }
}

fn sync_camera(
    mut events: MessageReader<CameraTransform>,
    mut query: Query<&mut Transform, With<Camera3d>>,
) {
    for event in events.read() {
        for mut transform in &mut query {
            *transform = event.pose.transform();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_down_camera_transform_is_finite() {
        let pose = CameraPose {
            position: [0.0, 20.0, 2.0],
            target: [0.0, 0.0, 2.0],
        };
        let transform = pose.transform();
        assert!(transform.translation.is_finite());
        assert!(transform.rotation.is_finite());
        let forward = transform.rotation * -Vec3::Z;
        let right = transform.rotation * Vec3::X;
        let up = transform.rotation * Vec3::Y;
        assert!(forward.y < -0.999);
        assert!(right.x < -0.999);
        assert!(up.z > 0.999);
    }

    #[test]
    fn grid_texture_has_complete_opaque_mip_chain() {
        let image = grid_texture();
        let levels = image.texture_descriptor.mip_level_count;
        assert_eq!(levels, 8);

        let data = image.data.expect("grid image has pixel data");
        let expected_len = (0..levels)
            .map(|level| {
                let size = GRID_TEXTURE_SIZE >> level;
                (size * size * 4) as usize
            })
            .sum::<usize>();
        assert_eq!(data.len(), expected_len);
        assert!(data.iter().skip(3).step_by(4).all(|&alpha| alpha == 255));

        let pixel = |x: u32, y: u32| {
            let offset = ((y * GRID_TEXTURE_SIZE + x) * 4) as usize;
            [data[offset], data[offset + 1], data[offset + 2]]
        };
        assert_eq!(pixel(0, 0), [35, 35, 35]);
        assert_eq!(pixel(4, 4), [220, 220, 220]);
    }
}
