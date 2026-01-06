/**
 * point_cloud.js - 修改后的GUI点云交互脚本 v6.3
 * 
 * 基于: gui/static/js/point_cloud.js
 * 修改内容:
 *   1. 添加 AdversarialCoach 控制器选项
 *   2. 添加 AdversarialCoach 参数配置面板
 *   3. 修改 YAML 生成逻辑，支持 AdversarialCoach
 *   4. v6.3: 添加 AUTO 策略提示（strategy=normal 自动选择战术）
 *   5. v6.3: 添加策略提示动态更新函数
 * 
 * 注意: 此文件是原文件的副本并进行了修改，原文件保持不变！
 */

import * as THREE from 'three';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GUI } from 'three/addons/libs/lil-gui.module.min.js';
import { FontLoader } from 'three/addons/loaders/FontLoader.js';
import { TextGeometry } from 'three/addons/geometries/TextGeometry.js';

window.ready_generate_car = false;
window.yaw = 0;

// ===== v6.2: 策略提示更新函数 =====
window.updateStrategyHint = function(selectElement) {
    const strategy = selectElement.value;
    const hintDiv = selectElement.parentElement.querySelector('#strategy_hint');
    if (!hintDiv) return;
    
    const lateralStrategies = ['cut_in', 'squeeze', 'overtake'];
    const longitudinalFrontStrategies = ['sudden_brake', 'gradual_slow'];
    const longitudinalBackStrategies = ['aggressive_follow'];
    const autoStrategies = ['normal'];
    
    if (autoStrategies.includes(strategy)) {
        hintDiv.style.background = '#e8f0fe';
        hintDiv.style.color = '#1a73e8';
        hintDiv.innerHTML = `
            ✓ <strong>AUTO 对抗 (strategy=normal)</strong><br>
            周车将先导航接近主车，再自动选择战术（cut_in/squeeze/brake等）。<br>
            任意初始位置可用，仍建议放在可行驶区域。
        `;
    } else if (lateralStrategies.includes(strategy)) {
        hintDiv.style.background = '#ffebee';
        hintDiv.style.color = '#c62828';
        hintDiv.innerHTML = `
            ⚠️ <strong>横向策略建议从邻道开始</strong><br>
            推荐车辆放在主车侧方约±3.5m，可减少兜底降级。<br>
            v6.3 会自动导航接近，但位置合理更自然。
        `;
    } else if (longitudinalFrontStrategies.includes(strategy)) {
        hintDiv.style.background = '#e8f5e9';
        hintDiv.style.color = '#2e7d32';
        hintDiv.innerHTML = `
            ✓ <strong>纵向策略(前方)</strong><br>
            请将车辆放置在主车前方同车道(lateral≈0)
        `;
    } else if (longitudinalBackStrategies.includes(strategy)) {
        hintDiv.style.background = '#e8f5e9';
        hintDiv.style.color = '#2e7d32';
        hintDiv.innerHTML = `
            ✓ <strong>纵向策略(后方)</strong><br>
            请将车辆放置在主车后方同车道(lateral≈0)
        `;
    }
};

let innerWidth_half = window.innerWidth/4;
const scene = new THREE.Scene();
let camera = new THREE.PerspectiveCamera(75, innerWidth_half / window.innerHeight, 0.01, 10000);

const origin = new THREE.Vector3(0, 0, 0);
const ambientLight = new THREE.AmbientLight(0x404040);
scene.add(ambientLight);

const leftCanvas = document.getElementById('leftCanvas');
const renderer = new THREE.WebGLRenderer({canvas: leftCanvas});

const resize = () => {
    innerWidth_half = window.innerWidth/4
    renderer.setSize(window.innerWidth/4, window.innerHeight);
    camera.aspect = window.innerWidth/4 / window.innerHeight;
    camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
renderer.setSize(window.innerWidth/4, window.innerHeight);

let controls = new OrbitControls(camera, renderer.domElement);
controls.minPolarAngle = Math.PI; 
controls.maxPolarAngle = Math.PI; 

const loader = new PLYLoader();
let pointCloud, pointCloudMaterial;
let point_cloud_center;

const gui = new GUI();
gui.domElement.style.left = '0.1%';
gui.domElement.style.position = 'absolute';

let totol_car_number = -1;
const cube_group = new THREE.Group();
scene.add(cube_group);
const cube_number_group = new THREE.Group();
scene.add(cube_number_group);
let confirm_flag = false;
let car_appearance_array = [];

const folder = gui.addFolder('Point Cloud Settings');
folder.add({ size: 0.001 }, 'size', 0.0001, 0.1).name('Point Size').onChange(function(value) {
    pointCloudMaterial.size = value;
});

const size = 0.01; 
const color = 0xffffff; 

function camera_switch()
{
    const camera_perspective = new THREE.PerspectiveCamera(75, innerWidth_half / window.innerHeight, 0.01, 10000);
    const camera_ortho = new THREE.OrthographicCamera(innerWidth_half / -2, innerWidth_half / 2, window.innerHeight / 2, window.innerHeight / -2, 0.01, 10000);
    if (camera instanceof THREE.PerspectiveCamera) {
        camera = camera_ortho;
        controls.dispose();
        controls = new OrbitControls(camera, renderer.domElement);
        camera.position.set(origin.x, origin.y-200, origin.z);

        const scale = 0.5; 
        camera_ortho.left *= scale;
        camera_ortho.right *= scale;
        camera_ortho.top *= scale;
        camera_ortho.bottom *= scale;
        camera_ortho.updateProjectionMatrix();

    } else {
        camera = camera_perspective;
        controls.dispose(); 
        controls = new OrbitControls(camera, renderer.domElement);
        camera.position.set(origin.x, origin.y-200, origin.z);
    }
    controls.update();
}

let keys = {
    w: false,
    a: false,
    s: false,
    d: false
};

function invert4(a) {
    let b00 = a[0] * a[5] - a[1] * a[4];
    let b01 = a[0] * a[6] - a[2] * a[4];
    let b02 = a[0] * a[7] - a[3] * a[4];
    let b03 = a[1] * a[6] - a[2] * a[5];
    let b04 = a[1] * a[7] - a[3] * a[5];
    let b05 = a[2] * a[7] - a[3] * a[6];
    let b06 = a[8] * a[13] - a[9] * a[12];
    let b07 = a[8] * a[14] - a[10] * a[12];
    let b08 = a[8] * a[15] - a[11] * a[12];
    let b09 = a[9] * a[14] - a[10] * a[13];
    let b10 = a[9] * a[15] - a[11] * a[13];
    let b11 = a[10] * a[15] - a[11] * a[14];
    let det =
        b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return null;
    return [
        (a[5] * b11 - a[6] * b10 + a[7] * b09) / det,
        (a[2] * b10 - a[1] * b11 - a[3] * b09) / det,
        (a[13] * b05 - a[14] * b04 + a[15] * b03) / det,
        (a[10] * b04 - a[9] * b05 - a[11] * b03) / det,
        (a[6] * b08 - a[4] * b11 - a[7] * b07) / det,
        (a[0] * b11 - a[2] * b08 + a[3] * b07) / det,
        (a[14] * b02 - a[12] * b05 - a[15] * b01) / det,
        (a[8] * b05 - a[10] * b02 + a[11] * b01) / det,
        (a[4] * b10 - a[5] * b08 + a[7] * b06) / det,
        (a[1] * b08 - a[0] * b10 - a[3] * b06) / det,
        (a[12] * b04 - a[13] * b02 + a[15] * b00) / det,
        (a[9] * b02 - a[8] * b04 - a[11] * b00) / det,
        (a[5] * b07 - a[4] * b09 - a[6] * b06) / det,
        (a[0] * b09 - a[1] * b07 + a[2] * b06) / det,
        (a[13] * b01 - a[12] * b03 - a[14] * b00) / det,
        (a[8] * b03 - a[9] * b01 + a[10] * b00) / det,
    ];
}


function updatePyramidFromEgo(newValue) {
    newValue = invert4(newValue);
    console.log("new_value",newValue);

    const ego_matrix = new THREE.Matrix4().fromArray([
        newValue[0], newValue[1], newValue[2],0,
        newValue[4], newValue[5], newValue[6],0,
        newValue[8], newValue[9], newValue[10],0,
        newValue[12], newValue[13], newValue[14],1
    ]);
    pyramidWireframe.matrix.copy(ego_matrix);
    pyramidWireframe.matrixAutoUpdate = false;
}
document.getElementById("reset_btn").addEventListener("click",()=>{
    let value =  [
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    ];
    updatePyramidFromEgo(value);
});


document.addEventListener('keydown', (event) => {
    if (event.key === 'a' || event.key === 'd' || event.key === 's' || event.key === 'w') {
        keys[event.key] = true;
    }
    updatePyramidFromEgo(window.ego);
});

document.addEventListener('keyup', (event) => {
    if (event.key === 'a' || event.key === 'd'|| event.key === 's' || event.key === 'w') {
        keys[event.key] = false;
    }
    updatePyramidFromEgo(window.ego);
});

const speed = 2;

const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
let isDragging = false;  
let startX, startY;
let first_point;
let first_point_chosen = false;
let arrowHelper = null; 


//camera
const pyramidGeometry = new THREE.ConeGeometry(2, 4, 4); 
pyramidGeometry.rotateY(Math.PI / 4); 
pyramidGeometry.rotateX(-Math.PI / 2); 
pyramidGeometry.translate(0,0,2);
const pyramidEdgesGeometry = new THREE.EdgesGeometry(pyramidGeometry);
const pyramidLineMaterial = new THREE.LineBasicMaterial({ color: 0xff0000 });
const pyramidWireframe = new THREE.LineSegments(pyramidEdgesGeometry, pyramidLineMaterial);
scene.add(pyramidWireframe);


function find_intersection() {
    raycaster.setFromCamera(mouse, camera);

    const ray = raycaster.ray;
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

    const intersectionPoint = new THREE.Vector3();
    const intersectionDistance = ray.intersectPlane(plane, intersectionPoint);

    if (intersectionDistance !== null) {
        console.log('Intersection point:', intersectionPoint);
        return intersectionPoint;
    } else {
        console.log('No intersection with the plane');
        return null;
    }
}

renderer.domElement.addEventListener('mousedown', (event) => {
    isDragging = false; 
    startX = event.clientX;
    startY = event.clientY;
    updatePyramidFromEgo(window.ego);
});

renderer.domElement.addEventListener('mouseup', (event) => {
    isDragging = false; 
    startX = event.clientX;
    startY = event.clientY;
    updatePyramidFromEgo(window.ego);
});

renderer.domElement.addEventListener('mousemove', (event) => {
    if (!isDragging) {
        const distanceX = Math.abs(event.clientX - startX);
        const distanceY = Math.abs(event.clientY - startY);
        if (distanceX > 2 || distanceY > 2) {
            isDragging = true; 
        }
    }
    if(first_point_chosen)
    {
        if (arrowHelper) {
            scene.remove(arrowHelper);
            arrowHelper = null;
        }
        // 修复：使用画布实际边界计算鼠标坐标
        const rect = renderer.domElement.getBoundingClientRect();
        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
        let new_point = find_intersection();
        if(!new_point) return;
        const dir = new THREE.Vector3(new_point.x - first_point.x, new_point.y - first_point.y, new_point.z - first_point.z).normalize();
        arrowHelper = new THREE.ArrowHelper(dir, first_point, 10, 0xff0000, 3, 3);
        scene.add(arrowHelper);
        window.yaw = -Math.atan2(dir.z, dir.x); 
    } 
});

renderer.domElement.addEventListener('click', (event) => { 
    if (!isDragging)
    {
        if(!first_point_chosen)
        {   
            if (arrowHelper) {
                scene.remove(arrowHelper);
                arrowHelper = null;
            }
            // 修复：使用画布实际边界计算鼠标坐标
            const rect = renderer.domElement.getBoundingClientRect();
            mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
            let xyz = find_intersection();
            if (!xyz) return;
            document.getElementById("x_value").innerHTML = xyz.x;
            document.getElementById("y_value").innerHTML = xyz.y;
            document.getElementById("z_value").innerHTML = xyz.z;
            const x_value = document.getElementById("x_value").innerHTML;
            const y_value = document.getElementById("y_value").innerHTML;
            const z_value = document.getElementById("z_value").innerHTML;
            const cube_geometry = new THREE.BoxGeometry(3, 3, 3);
            const cube_material = new THREE.MeshBasicMaterial({ color: 0xff0000 });
            const cube = new THREE.Mesh(cube_geometry, cube_material);
            cube.position.set(x_value, y_value, z_value);   
            if (!confirm_flag && cube_group.children.length!==0) {
                cube_group.remove(cube_group.children[cube_group.children.length - 1]);
            }
            cube_group.add(cube);
            first_point_chosen = true;
            window.ready_generate_car = false;
            first_point = xyz;
        }
        else if (first_point_chosen) {
            first_point_chosen = false;
            confirm_flag = false;
            window.ready_generate_car = true;
        }
    }
});

document.getElementById("generate_btn").addEventListener("click", function () {
    if (window.ready_generate_car)
    {
        if (arrowHelper) {
            scene.remove(arrowHelper);
            arrowHelper = null;
        }
        cube_group.children[cube_group.children.length - 1].material.color.set(0x00ff00);
        confirm_flag = true;
        totol_car_number+=1;

        const x_value = document.getElementById("x_value").innerHTML;
        const y_value = document.getElementById("y_value").innerHTML;
        const z_value = document.getElementById("z_value").innerHTML;
        const font_loader = new FontLoader();
        font_loader.load('https://threejs.org/examples/fonts/helvetiker_regular.typeface.json', function(font) {
            const textGeometry = new TextGeometry((totol_car_number).toString(), { 
            font: font,
            size: 6, 
            height: 0.2, 
            curveSegments: 12
            });  
            const textMaterial = new THREE.MeshBasicMaterial({ color: 0x00ff00 }); 
            const textMesh = new THREE.Mesh(textGeometry, textMaterial);
            textMesh.rotateX(Math.PI / 2); 
            textMesh.position.set(x_value + 2.0, y_value, z_value);
            cube_number_group.add(textMesh); 
        });

        var table = document.getElementById("table");
        var length = table.rows.length;
        
        var row = table.insertRow(-1);
        var car_id = row.insertCell(0);
        var car_yaw = row.insertCell(1);
        var car_type = row.insertCell(2);
        var car_speed = row.insertCell(3);
        var car_kwargs = row.insertCell(4);
        var car_btn = row.insertCell(5);
        car_id.innerHTML = totol_car_number;
        car_yaw.innerHTML = `<input type='range' min='-3.14' max='3.14' step='0.01' value='${window.yaw.toFixed(2)}'>
    <span class='value-display'>${window.yaw.toFixed(2)}</span>`;
        car_speed.innerHTML = "<input type='range' min='0' max='4' step='0.1' value='2'><span class='value-display'>2</span>";
        
        // ===== v2.0: 添加 AdversarialController 选项 =====
        car_type.innerHTML = `<select>
            <option>Constant</option>
            <option>IDM</option>
            <option>Attack</option>
            <option value="AdversarialController" style="color: #ff6600; font-weight: bold;">🎯 AdversarialController</option>
        </select>`;
        
        car_kwargs.className = "car_kwargs";
        car_kwargs.innerHTML = "None";
        car_btn.innerHTML = "<button class='update_btn'>update</button> <button class='delete_btn'>delete</button>";
        
        const yawRange = row.querySelectorAll("input[type='range']")[0];
        const yawDisplay = row.querySelectorAll(".value-display")[0];
        const speedRange = row.querySelectorAll("input[type='range']")[1]; 
        const speedDisplay = row.querySelectorAll(".value-display")[1]

        yawRange.addEventListener("input", function() {
            yawDisplay.textContent = this.value;
        });
        speedRange.addEventListener("input", function() {
            speedDisplay.textContent = this.value;
        });
        const typeSelect = row.querySelector("select");
        typeSelect.addEventListener("change", function () {
            const carType = this.value;
            const carOptionsCell = row.querySelector(".car_kwargs");
            console.log(carOptionsCell)

            if (carType === "Attack") {
                carOptionsCell.innerHTML = `
                    <label for="pred_steps">pred_steps:</label>
                    <input type="number" id="pred_steps" min="1" max="30" value="20"><br>
                    <label for="ATTACK_FREQ">ATTACK_FREQ:</label>
                    <input type="number" id="ATTACK_FREQ" min="1" max="20" value="10"><br>
                    <label for="best_k">best_k:</label>
                    <input type="number" id="best_k" min="1" max="20" value="10">
                `;
            } 
                        // ===== v2.0: 添加 AdversarialController 参数面板 =====
            else if (carType === "AdversarialController") {
                carOptionsCell.innerHTML = `
                    <div style="background: #e8f5e9; padding: 8px; border-radius: 4px; border: 1px solid #4caf50; font-size: 12px;">
                        <strong style="color: #2e7d32;">🎯 对抗控制器 v2.0 (模块化)</strong><br><br>
                        
                        <div style="background: #c8e6c9; padding: 4px; margin: 4px 0; border-radius: 2px; color: #1b5e20; font-size: 11px;">
                            ✓ 自动根据位置选择对抗策略<br>
                            ✓ 支持: CHASE / CUTIN / BRAKE / BLOCK / SQUEEZE<br>
                            ✓ 物理约束 + 安全护盾自动生效
                        </div>
                        
                        <label for="initial_speed">initial_speed (初始速度 m/s):</label>
                        <input type="number" id="initial_speed" min="1" max="20" step="1" value="5">
                    </div>
                `;
            }
            else {
                carOptionsCell.innerHTML = "None";
            }
        });
        car_appearance_array.push(document.getElementById("car_appearance_selector").value.replace(".splat",""));
    }
});

document.addEventListener('click', (e) => {
    const btn = e.target;
    if (btn.classList.contains('delete_btn')) {
        var row = btn.parentNode.parentNode; 
        var table = row.parentNode; 
        var rows = Array.from(table.rows);
        var rowIndex = rows.indexOf(row)-1;
        cube_group.remove(cube_group.children[rowIndex]);
        cube_number_group.remove(cube_number_group.children[rowIndex]);
        car_appearance_array.splice(rowIndex, 1);
    }
});

document.getElementById("reset_btn").addEventListener("click",()=>{
    pyramidWireframe.position.z = 2;
    pyramidWireframe.rotation.x = 0;
    pyramidWireframe.rotation.y = 0;
});

async function getHeight(x, z) {
    const response = await fetch('get_height', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ x, z })
    });
    const result = await response.json();
    console.log("result",result);
    return result;
}

document.getElementById("saveConfigBtn").addEventListener("click", async () => {
    const table = document.getElementById("table");
    const rows = table.rows;
    const yamlContent = [];
    let load_HD_map = true;  // v8.0: 默认启用HD地图以获得更好的对抗行为
    let has_adversarial = false;

    // v8.0: 添加配置文件头部注释
    yamlContent.push("# Adversarial Driving Behavior Config (v8.0)");
    yamlContent.push("# Generated by HUGSIM GUI");
    yamlContent.push("# Note:");
    yamlContent.push("#  - v8.0: HD地图默认启用，NPC使用LaneGraph进行智能路径规划");
    yamlContent.push("#  - 推荐 strategy=normal，周车会先导航接近再自动选择对抗战术");
    yamlContent.push("#  - HD地图提供车道边界约束，使对抗行为更加真实");
    yamlContent.push("");
    yamlContent.push("mode: adversarial_test");  // 修改默认模式
    if (rows.length <= 1) { 
        yamlContent.push("plan_list: []");
    } else {
        yamlContent.push("plan_list:");
        for (let i = 1; i < rows.length; i++) { 
            const cells = rows[i].cells;
            const carId = cells[0].innerText;
            const carYaw = cells[1].querySelector("input").value; 
            const carType = cells[2].querySelector("select").value; 
            let car_speed = cells[3].querySelector("input").value;

            const cube = cube_group.children[i - 1];
            const x = parseFloat(cube.position.x);
            const y = -0.3;
            const z = parseFloat(cube.position.z);
            const car_appearance = car_appearance_array[i-1];
            let carYaw_save = -carYaw - Math.PI/2;
            yamlContent.push(`- - ${x.toFixed(2)}`);
            yamlContent.push(`  - ${z.toFixed(2)}`); 
            yamlContent.push(`  - ${y.toFixed(2)}`);
            yamlContent.push(`  - ${carYaw_save}`);
            yamlContent.push(`  - ${car_speed}`);
            yamlContent.push(`  - "${car_appearance}"`);
            
            // ===== v2.0: 修改 YAML 生成逻辑 =====
            if (carType === "AdversarialController") {
                has_adversarial = true;
                // v2.0: 使用新的模块化 AdversarialController
                yamlContent.push(`  - AdversarialController`);
                
                // 获取 AdversarialController v2.0 参数 (简化接口)
                const initial_speed = cells[4].querySelector("#initial_speed")?.value || "5";
                
                // 使用内联字典格式
                yamlContent.push(`  - {initial_speed: ${initial_speed}}`);
            }
            else {
                // 其他控制器保持原逻辑
                yamlContent.push(`  - ${carType}Planner`);
                if (carType === "Attack") {
                    const predSteps = cells[4].querySelector("#pred_steps").value;
                    const attackFreq = cells[4].querySelector("#ATTACK_FREQ").value;
                    const best_k = cells[4].querySelector("#best_k").value;
                    yamlContent.push(`  - pred_steps: ${predSteps}`);
                    yamlContent.push(`    ATTACK_FREQ: ${attackFreq}`);
                    yamlContent.push(`    best_k: ${best_k}`);
                } 
                else{
                    yamlContent.push(`  - {}`);
                }
            }
            
            // v8.0: 所有控制器都受益于HD地图
            // AdversarialController使用LaneGraph进行智能路径规划
            // IDM使用HD地图进行车道跟随
        }
    }
    // v8.0: HD地图默认启用，提供车道边界和拓扑信息
    // 如果map_cache可用，系统会自动使用CachedUnifiedMap
    // 必需的场景参数
    yamlContent.push(`scene_name: ${scene_name}`);  // 使用正确的场景目录名
    yamlContent.push("iteration: 30000");
    yamlContent.push("sh_degree: 3");
    yamlContent.push(`load_HD_map: ${load_HD_map}`);
    yamlContent.push("white_background: false");
    yamlContent.push("data_device: cpu");
    yamlContent.push("data_type: nuscenes");
    
    // Ego车辆初始状态
    yamlContent.push("start_euler:");
    yamlContent.push("- 0.0");
    yamlContent.push("- 0.0");
    yamlContent.push("- 0.0");
    yamlContent.push("start_ab:");
    yamlContent.push("- 0.0");
    yamlContent.push("- 0.0");
    yamlContent.push("start_velo: 1");
    yamlContent.push("start_steer: 0");
    
    // 其他必需参数
    yamlContent.push("target: 60");
    yamlContent.push("affine: false");
    yamlContent.push("quiet: false");
    yamlContent.push("ignore_dynamic: false");
    yamlContent.push("unicycle: false");

    const yamlString = yamlContent.join("\n");

    const blob = new Blob([yamlString], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "adversarial_config.yaml";  // 修改默认文件名
    a.click();
    URL.revokeObjectURL(url);
});

async function load_ply() {
    return new Promise((resolve) => {
        loader.setCustomPropertyNameMapping({
            semantic: ['semantic'],
        });
        loader.load(`/smt/${smt_file}`, function (geometry) {
            if (geometry.attributes.color !== undefined) {
                pointCloudMaterial = new THREE.PointsMaterial({ vertexColors: true });
            } else {
                pointCloudMaterial = new THREE.PointsMaterial({ color: color, size: size });
                folder.addColor({ color: '#ffffff' }, 'color').name('Point Color').onChange(function(value) {
                 pointCloudMaterial.color = new THREE.Color(value);
                });
            }
            pointCloudMaterial.size = 0.001;
            pointCloud = new THREE.Points(geometry, pointCloudMaterial);
            scene.add(pointCloud);
            point_cloud_center = geometry.boundingSphere.center;
            resolve();
        });
    });
}

async function init() {
    console.log('init - Adversarial GUI');
    await load_ply();

    camera.position.set(origin.x, origin.y-200, origin.z);
    camera.lookAt(origin.x, origin.y, origin.z);
    controls.target.set(origin.x, origin.y, origin.z);
    controls.update();
    animate();
}

function animate() {
    requestAnimationFrame(animate);
    renderer.render(scene, camera);
    controls.target.set(origin.x, origin.y, origin.z);
    controls.update();
}

console.log("Adversarial GUI initialized");
init();

