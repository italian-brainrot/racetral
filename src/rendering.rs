use bevy::{
    asset::RenderAssetUsages, camera::RenderTarget, prelude::*,
    render::render_resource::TextureFormat,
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
        Transform::from_translation(Vec3::from(self.position))
            .looking_at(Vec3::from(self.target), Vec3::Y)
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

pub struct RenderingPlugin {
    pub config: RenderConfig,
}

impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.config)
            .init_resource::<OffscreenTarget>()
            .add_systems(Startup, setup_offscreen_renderer)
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
